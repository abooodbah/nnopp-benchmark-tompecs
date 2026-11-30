"""Identical CPU-only classification tasks on serial, joblib, Dask and Ray.

The CLI supervises a fresh Python child so the recorded process-lifecycle wall
time includes interpreter launch and exit. See docs/HARNESS_CONTRACT.md.
Scientific libraries are intentionally imported only inside worker preparation.

Copy of benchmark_harness_cputime.py with one added flag, --settings {benchmark,default}
(paper_v2/PLAN_cpu_library_defaults_2026-11-23.md, step 2). "benchmark" runs the original
code path. "default" passes only the scale to each library and leaves every other library
argument at its default; dashboards, log forwarding, retries and purity stay as in "benchmark".
For Dask in "default" mode a task slot is identified as pid:thread_id.
"""
from __future__ import annotations

import time

MODULE_ENTRY_TIME = time.perf_counter()

import argparse
import collections
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import traceback
import uuid
import warnings

SCHEMA_VERSION = 1
RAY_OBJECT_STORE_MEMORY_BYTES = 256 * 1024 * 1024
THREAD_ENV = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
)
WORKLOADS = ("covertype", "20newsgroups", "har")
BACKENDS = ("serial", "joblib", "joblib_threading", "dask", "ray")
_DATA_CACHE = {}
_KERNELS = None
_THREAD_LIMITER = None
_KERNEL_LOCK = threading.RLock()
_DATA_LOCK = threading.RLock()
_THREAD_BACKEND_MODE = False
_WARNING_LOCAL = threading.local()
SLOT_IDENTITY_ENV = "NNOPP_SLOT_IDENTITY"


def _thread_slots():
    return _THREAD_BACKEND_MODE or os.environ.get(SLOT_IDENTITY_ENV) == "thread"


def configure_cpu_environment():
    previous = {name: os.environ.get(name) for name in THREAD_ENV}
    for name in THREAD_ENV:
        os.environ[name] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    os.environ["ROCR_VISIBLE_DEVICES"] = ""
    return previous


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    with open(path, encoding="utf-8-sig") as stream:
        return json.load(stream)


def atomic_json(path, value):
    """Publish a complete JSON document, never a partially written result."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with open(temporary, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def batch_directory(output_path):
    output_path = Path(output_path)
    return output_path.with_name(output_path.stem + "_batches")


def persist_batch(output_path, batch):
    """Write a completed batch once; its finished write time lives in final JSON."""
    sidecar = batch_directory(output_path) / ("batch_%03d.json" % batch["batch_index"])
    if sidecar.exists():
        raise FileExistsError("Refusing to overwrite a completed batch: " + str(sidecar))
    batch["sidecar"] = str(sidecar.resolve())
    # The duration is unknowable inside the write being measured. Preserve null
    # in the immutable sidecar, then retain the observed duration in memory.
    batch["persistence_seconds"] = None
    begin = time.perf_counter()
    atomic_json(sidecar, batch)
    batch["persistence_seconds"] = time.perf_counter() - begin


def recover_batch_sidecars(output_path, result):
    """Recover returned batches after interruption without treating them as a pass."""
    batches = {batch["batch_index"]: batch for batch in result.get("batches", [])}
    recovered, errors = [], []
    for path in batch_directory(output_path).glob("batch_*.json"):
        try:
            batch = read_json(path)
            index = batch["batch_index"]
            if type(index) is not int or index < 0 or path.name != "batch_%03d.json" % index:
                raise ValueError("Invalid sidecar batch identity")
            if index not in batches:
                batches[index] = batch
                recovered.append(index)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append({"path": str(path), "error": str(exc)})
    result["batches"] = [batches[index] for index in sorted(batches)]
    result["batch_sidecar_recovery"] = {"recovered_batch_indices": sorted(recovered), "errors": errors}


def validate_manifest(manifest, workload):
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Task manifest schema_version must be 1")
    if workload not in WORKLOADS or manifest.get("workload") != workload:
        raise ValueError("Manifest workload must equal --workload")
    tasks = manifest.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Task manifest needs a nonempty tasks list")
    ids = []
    allowed = ({"max_iter", "max_leaf_nodes", "learning_rate", "l2_regularization",
                "min_samples_leaf", "max_bins", "max_depth"}
               if workload == "covertype" else
               {"max_iter", "alpha", "penalty", "l1_ratio", "average",
                "fit_intercept", "learning_rate", "eta0", "power_t"})
    for task in tasks:
        if not isinstance(task, dict) or set(task) - {"task_id", "seed", "params"}:
            raise ValueError("Task accepts only task_id, seed, params")
        task_id = task.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("Every task_id must be a nonempty string")
        seed = task.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
            raise ValueError("Every seed must be an integer in [0, 2**32)")
        params = task.get("params", {})
        if not isinstance(params, dict) or set(params) - allowed:
            raise ValueError("Task params contain unsupported or workload-changing controls")
        canonical_hash(task)  # Reject NaN/Infinity before launching workers.
        ids.append(task_id)
    if len(set(ids)) != len(ids):
        raise ValueError("Task IDs must be unique")
    return tasks


def dataset_description(dataset_dir):
    root = Path(dataset_dir).resolve()
    metadata_path = root / "metadata.json"
    metadata = read_json(metadata_path)
    if metadata.get("schema_version") != 1:
        raise ValueError("Dataset metadata schema_version must be 1")
    fmt = metadata.get("format")
    if fmt not in {"dense_npy", "dense_npz", "sparse_csr_npz"}:
        raise ValueError("Unsupported dataset format")
    filenames = metadata.get("files", {})
    expected = {"data"} if fmt == "dense_npz" else {"X_train", "X_test", "y_train", "y_test"}
    if set(filenames) != expected:
        raise ValueError("Dataset files keys do not match its format")
    paths = {}
    for key, filename in filenames.items():
        path = (root / filename).resolve()
        if root not in path.parents or not path.is_file():
            raise ValueError("Dataset file must exist inside its dataset directory")
        paths[key] = path
    return metadata, paths


def dataset_provenance(dataset_dir, workload):
    metadata, paths = dataset_description(dataset_dir)
    if metadata.get("name") != workload:
        raise ValueError("Dataset name must equal --workload")
    paths = {"metadata": Path(dataset_dir).resolve() / "metadata.json", **paths}
    files = {}
    for key, path in paths.items():
        stat = path.stat()
        files[key] = {"path": str(path), "sha256": file_hash(path),
                      "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    identity = {key: value["sha256"] for key, value in files.items()}
    return {"metadata": metadata, "files": files, "sha256": canonical_hash(identity)}


def dataset_unchanged(provenance):
    for info in provenance["files"].values():
        stat = Path(info["path"]).stat()
        if (stat.st_size, stat.st_mtime_ns) != (info["size_bytes"], info["mtime_ns"]):
            return False
    return True


def import_kernels():
    # threadpoolctl changes process-wide numerical pools. Complete initialization
    # once, before any model fits, even when multiple application threads arrive.
    with _KERNEL_LOCK:
        return _import_kernels_unlocked()


def _import_kernels_unlocked():
    global _KERNELS, _THREAD_LIMITER
    if _KERNELS is None:
        configure_cpu_environment()
        import numpy as np
        from scipy import sparse
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import SGDClassifier
        from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
        from threadpoolctl import threadpool_info, threadpool_limits
        import psutil
        # Retain this object for the process lifetime; no restoration between tasks.
        _THREAD_LIMITER = threadpool_limits(limits=1)
        _KERNELS = dict(np=np, sparse=sparse, hgb=HistGradientBoostingClassifier,
                        sgd=SGDClassifier, accuracy=accuracy_score,
                        balanced_accuracy=balanced_accuracy_score, f1=f1_score,
                        threadpool_info=threadpool_info, psutil=psutil)
    return _KERNELS


def load_dataset(dataset_dir):
    """Read each prepared split once per process, marking array buffers readonly."""
    with _DATA_LOCK:
        return _load_dataset_unlocked(dataset_dir)


def _load_dataset_unlocked(dataset_dir):
    key = str(Path(dataset_dir).resolve())
    if key in _DATA_CACHE:
        return _DATA_CACHE[key], True
    k = import_kernels()
    np, sparse = k["np"], k["sparse"]
    metadata, paths = dataset_description(key)
    if metadata["format"] == "dense_npz":
        with np.load(paths["data"], allow_pickle=False) as archive:
            data = {name: archive[name] for name in ("X_train", "X_test", "y_train", "y_test")}
    else:
        data = {}
        for name, path in paths.items():
            if name.startswith("X_") and metadata["format"] == "sparse_csr_npz":
                data[name] = sparse.load_npz(path).tocsr()
            else:
                # Deliberately materialize a private copy per worker for both
                # dense and sparse formats; no backend gets implicit mmap sharing.
                data[name] = np.load(path, allow_pickle=False)
    for split in ("train", "test"):
        x, y = data["X_" + split], data["y_" + split]
        if x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.shape[0] or not len(y):
            raise ValueError("Invalid or empty X/y split dimensions")
        if y.dtype.kind not in "iu" or not np.isfinite(y).all():
            raise ValueError("Classification labels must be finite integers")
        buffers = (x.data, x.indices, x.indptr) if sparse.issparse(x) else (x,)
        if not np.isfinite(buffers[0]).all():
            raise ValueError("Features must be finite")
        for array in (*buffers, y):
            array.flags.writeable = False
    if data["X_train"].shape[1] != data["X_test"].shape[1]:
        raise ValueError("Training and test feature counts differ")
    if not set(np.unique(data["y_test"])).issubset(np.unique(data["y_train"])):
        raise ValueError("Test labels include an unseen training class")
    data["metadata"] = metadata
    _DATA_CACHE[key] = data
    return data, False


def worker_identity():
    pid, thread_id = os.getpid(), threading.get_native_id()
    threaded = _thread_slots()
    return {"pid": pid, "thread_id": thread_id,
            "worker_id": "%s:%s" % (pid, thread_id) if threaded else str(pid),
            "worker_identity_kind": "thread" if threaded else "process"}


def process_snapshot():
    result = {**worker_identity(), "hostname": socket.gethostname()}
    try:
        import psutil
        process = psutil.Process()
        result.update(rss_bytes=process.memory_info().rss,
                      affinity=process.cpu_affinity() if hasattr(process, "cpu_affinity") else None,
                      os_thread_count=process.num_threads())
    except (ImportError, OSError):
        result.update(rss_bytes=None, affinity=None, os_thread_count=None)
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        result["process_lifetime_peak_rss_bytes"] = int(peak if sys.platform == "darwin" else peak * 1024)
    except ImportError:
        result["process_lifetime_peak_rss_bytes"] = None
    return result


def barrier_receipt(directory, workers, timeout, phase, dataset_dir=None):
    """Observe each process, or each thread in the explicit threading backend."""
    begin = time.perf_counter()
    configure_cpu_environment()
    receipt = {"phase": phase, "status": "ok", **worker_identity()}
    try:
        if dataset_dir is not None:
            imports = time.perf_counter()
            k = import_kernels()
            receipt["kernel_import_seconds"] = time.perf_counter() - imports
            loading = time.perf_counter()
            data, hit = load_dataset(dataset_dir)
            receipt.update(data_load_seconds=time.perf_counter() - loading,
                           cache_hit=hit,
                           train_shape=list(data["X_train"].shape),
                           test_shape=list(data["X_test"].shape),
                           native_threadpools=k["threadpool_info"]())
        receipt.update(process_snapshot())
    except Exception:
        receipt.update(status="failed", error=traceback.format_exc())
    receipt["work_before_barrier_seconds"] = time.perf_counter() - begin
    # A colon is not a legal Windows filename; the receipt retains canonical ID.
    marker = Path(directory) / (receipt["worker_id"].replace(":", "_") + ".json")
    atomic_json(marker, receipt)
    deadline = begin + timeout
    while len(list(Path(directory).glob("*.json"))) < workers:
        if time.perf_counter() > deadline:
            raise TimeoutError("Timed out waiting for distinct execution workers at " + phase)
        time.sleep(0.01)
    receipt["barrier_wait_seconds"] = time.perf_counter() - begin - receipt["work_before_barrier_seconds"]
    return receipt


def readiness_identities(receipts, workers, threaded=False, processes=None):
    if len(receipts) != workers or any(row.get("status") != "ok" for row in receipts):
        raise RuntimeError("Readiness did not return all successful worker receipts")
    if processes is not None:
        if len({row["pid"] for row in receipts}) != processes:
            raise RuntimeError("Thread slots must belong to exactly %d processes" % processes)
        for row in receipts:
            if (row.get("worker_identity_kind") != "thread"
                    or type(row.get("thread_id")) is not int
                    or row.get("worker_id") != "%s:%s" % (row["pid"], row["thread_id"])):
                raise RuntimeError("Invalid thread-slot identity")
        identities = {row["worker_id"] for row in receipts}
    elif threaded:
        if len({row["pid"] for row in receipts}) != 1:
            raise RuntimeError("Thread workers must belong to exactly one process")
        for row in receipts:
            if (row.get("worker_identity_kind") != "thread"
                    or type(row.get("thread_id")) is not int
                    or row.get("worker_id") != "%s:%s" % (row["pid"], row["thread_id"])):
                raise RuntimeError("Invalid thread-worker identity")
        identities = {row["worker_id"] for row in receipts}
    else:
        identities = {str(row["pid"]) for row in receipts}
    if len(identities) != workers:
        raise RuntimeError("Readiness did not observe every distinct execution worker")
    return identities


def start_thread_warning_routing():
    """One process policy; no concurrent catch_warnings contexts during fits."""
    context = warnings.catch_warnings()
    context.__enter__()
    original_showwarning = warnings.showwarning
    warnings.simplefilter("always")

    def route(message, category, filename, lineno, file=None, line=None):
        records = getattr(_WARNING_LOCAL, "records", None)
        if records is None:
            original_showwarning(message, category, filename, lineno, file=file, line=line)
        else:
            records.append({"category": category.__name__, "message": str(message)})

    warnings.showwarning = route
    return context


def estimator_for(workload, task):
    k = import_kernels()
    if workload == "covertype":
        parameters = dict(max_iter=40, max_leaf_nodes=31, learning_rate=0.1,
                          l2_regularization=0.0, min_samples_leaf=20,
                          max_bins=255, max_depth=None, categorical_features=None)
        parameters.update(task.get("params", {}))
        return k["hgb"](random_state=task["seed"], early_stopping=False, **parameters)
    parameters = dict(max_iter=20, tol=None, alpha=0.0001, penalty="l2",
                      average=False, shuffle=True, fit_intercept=True,
                      learning_rate="optimal")
    parameters.update(task.get("params", {}))
    return k["sgd"](random_state=task["seed"], loss="log_loss", early_stopping=False,
                    n_jobs=1, **parameters)


def execute_task(dataset_dir, workload, task, batch_index):
    begin = time.perf_counter()
    cpu_begin = time.process_time()
    before = process_snapshot()
    result = {"task_id": task["task_id"], "task_sha256": canonical_hash(task),
              "seed": task["seed"], "batch_index": batch_index,
              "status": "failed", "process_before": before,
              "cpu_measurement_scope": (
                  "overlapping process-wide CPU across concurrent thread tasks; per-task CPU attribution unavailable"
                  if _THREAD_BACKEND_MODE else "task process CPU delta including framework/background work"),
              "memory_measurement_scope": (
                  "shared process RSS and lifetime high-water mark across concurrent thread tasks"
                  if _THREAD_BACKEND_MODE else "worker process RSS and lifetime high-water mark, including cache and earlier tasks")}
    if _THREAD_BACKEND_MODE:
        _WARNING_LOCAL.records = []
    try:
        k = import_kernels()
        np = k["np"]
        loading = time.perf_counter()
        data, hit = load_dataset(dataset_dir)
        result.update(dataset_cache_hit=hit, data_access_seconds=time.perf_counter() - loading)
        estimator = estimator_for(workload, task)
        result["estimator_parameters"] = estimator.get_params(deep=False)
        with (nullcontext() if _THREAD_BACKEND_MODE else warnings.catch_warnings(record=True)) as caught:
            if not _THREAD_BACKEND_MODE:
                warnings.simplefilter("always")
            fit_begin = time.perf_counter()
            estimator.fit(data["X_train"], data["y_train"])
            result["fit_seconds"] = time.perf_counter() - fit_begin
            prediction_begin = time.perf_counter()
            predictions = estimator.predict(data["X_test"])
            result["predict_seconds"] = time.perf_counter() - prediction_begin
        if not _THREAD_BACKEND_MODE:
            result["warnings"] = [{"category": item.category.__name__, "message": str(item.message)}
                                  for item in caught]
        encoded = np.asarray(predictions, dtype="<i8").tobytes(order="C")
        result["prediction_sha256"] = hashlib.sha256(encoded).hexdigest()
        result["quality"] = {
            "accuracy": float(k["accuracy"](data["y_test"], predictions)),
            "balanced_accuracy": float(k["balanced_accuracy"](data["y_test"], predictions)),
            "macro_f1": float(k["f1"](data["y_test"], predictions, average="macro", zero_division=0)),
            "n_test": int(len(predictions)),
        }
        result["native_threadpools"] = k["threadpool_info"]()
        if any(item["num_threads"] != 1 for item in result["native_threadpools"]):
            raise RuntimeError("A native numerical threadpool is not limited to one thread")
        result["status"] = "ok"
    except Exception:
        result["error"] = traceback.format_exc()
    finally:
        if _THREAD_BACKEND_MODE:
            result["warnings"] = _WARNING_LOCAL.records
            del _WARNING_LOCAL.records
    result["process_after"] = process_snapshot()
    result["elapsed_seconds"] = time.perf_counter() - begin
    cpu_elapsed = time.process_time() - cpu_begin
    result["process_cpu_seconds"] = None if _THREAD_BACKEND_MODE else cpu_elapsed
    result["shared_process_cpu_seconds"] = cpu_elapsed if _THREAD_BACKEND_MODE else None
    return result


def check_batch(tasks, results):
    expected = [task["task_id"] for task in tasks]
    actual = [result.get("task_id") for result in results]
    complete = collections.Counter(expected) == collections.Counter(actual)
    expected_hashes = {task["task_id"]: canonical_hash(task) for task in tasks}
    identities_match = all(row.get("task_sha256") == expected_hashes.get(row.get("task_id"))
                           for row in results)
    return {"expected_count": len(tasks), "returned_count": len(results),
            "ids_complete": complete, "task_hashes_match": identities_match,
            "all_tasks_ok": complete and identities_match and all(row.get("status") == "ok" for row in results)}


def quality_signature(results):
    return {row["task_id"]: {"prediction_sha256": row["prediction_sha256"],
                              "quality": row["quality"]}
            for row in results if row.get("status") == "ok"}


class Backend:
    """Single-node task slots in processes or explicit threads; no task retries."""

    def __init__(self, name, workers, settings="benchmark"):
        self.name, self.workers, self.settings = name, workers, settings
        self.dask_split = None
        self.parallel = self.client = self.cluster = self.ray = None
        self._remote_functions = {}

    def import_framework(self):
        if self.name in {"joblib", "joblib_threading"}:
            from joblib import Parallel, delayed
            self.Parallel, self.delayed = Parallel, delayed
        elif self.name == "dask":
            from distributed import Client, LocalCluster
            self.Client, self.LocalCluster = Client, LocalCluster
        elif self.name == "ray":
            import ray
            self.ray = ray

    def start(self):
        if self.settings == "default":
            return self.start_default()
        if self.name in {"joblib", "joblib_threading"}:
            backend_name = "threading" if self.name == "joblib_threading" else "loky"
            self.parallel = self.Parallel(n_jobs=self.workers, backend=backend_name,
                                          batch_size=1, pre_dispatch="all",
                                          max_nbytes=None)
            self.parallel.__enter__()
        elif self.name == "dask":
            self.cluster = self.LocalCluster(n_workers=self.workers, threads_per_worker=1,
                                             processes=True, dashboard_address=None,
                                             memory_limit=0, silence_logs=40)
            self.client = self.Client(self.cluster, set_as_default=False)
            self.client.wait_for_workers(self.workers, timeout=180)
        elif self.name == "ray":
            self.ray.init(address="local", num_cpus=self.workers, num_gpus=0,
                          object_store_memory=RAY_OBJECT_STORE_MEMORY_BYTES,
                          include_dashboard=False, log_to_driver=False,
                          ignore_reinit_error=False)

    def start_default(self):
        """The library defaults at the same scale; observability held as in start()."""
        if self.name in {"joblib", "joblib_threading"}:
            backend_name = "threading" if self.name == "joblib_threading" else "loky"
            self.parallel = self.Parallel(n_jobs=self.workers, backend=backend_name)
            self.parallel.__enter__()
        elif self.name == "dask":
            processes, threads = self.dask_split
            self.cluster = self.LocalCluster(n_workers=processes, threads_per_worker=threads,
                                             dashboard_address=None, silence_logs=40)
            self.client = self.Client(self.cluster, set_as_default=False)
            self.client.wait_for_workers(processes, timeout=180)
        elif self.name == "ray":
            self.ray.init(address="local", num_cpus=self.workers, num_gpus=0,
                          include_dashboard=False, log_to_driver=False,
                          ignore_reinit_error=False)
        else:
            raise ValueError("--settings default applies to joblib, joblib_threading, dask and ray")

    def map(self, function, arguments):
        if self.name == "serial":
            return [function(*args) for args in arguments]
        if self.name in {"joblib", "joblib_threading"}:
            return self.parallel(self.delayed(function)(*args) for args in arguments)
        if self.name == "dask":
            futures = [self.client.submit(function, *args, pure=False, retries=0)
                       for args in arguments]
            try:
                return self.client.gather(futures)
            finally:
                for future in futures:
                    future.release()
        remote = self._remote_functions.get(function.__name__)
        if remote is None:
            remote = self.ray.remote(num_cpus=1, num_gpus=0, max_retries=0)(function)
            self._remote_functions[function.__name__] = remote
        return self.ray.get([remote.remote(*args) for args in arguments])

    def close(self):
        if self.parallel is not None:
            self.parallel.__exit__(None, None, None)
            # Parallel intentionally retains reusable loky workers. A fresh CLI
            # condition owns this executor and explicitly ends those processes.
            if self.name == "joblib" and self.workers > 1:
                from joblib.externals.loky import get_reusable_executor
                get_reusable_executor().shutdown(wait=True, kill_workers=True)
        if self.client is not None:
            self.client.close()
        if self.cluster is not None:
            self.cluster.close(timeout=60)
        if self.ray is not None and self.ray.is_initialized():
            self.ray.shutdown()


class DriverRSSSampler:
    def __init__(self, interval=0.05):
        self.interval = interval
        self.samples = []
        self.stop_event = threading.Event()
        self.thread = None
        self.start_time = time.perf_counter()

    def start(self):
        import psutil
        process = psutil.Process()

        def sample():
            while True:
                self.samples.append([time.perf_counter() - self.start_time, process.memory_info().rss])
                if self.stop_event.wait(self.interval):
                    break

        self.thread = threading.Thread(target=sample, name="driver-rss-sampler", daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=5)
        return {"scope": "driver process only; includes task memory for serial, joblib workers=1, and joblib_threading",
                "interval_seconds": self.interval,
                "sampled_peak_rss_bytes": max((sample[1] for sample in self.samples), default=None),
                "samples_elapsed_seconds_rss_bytes": self.samples}


def package_versions():
    versions = {}
    for package in ("numpy", "scipy", "scikit-learn", "joblib", "dask", "distributed", "ray", "psutil", "threadpoolctl"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def run_condition(args, entry_time=None):
    global _THREAD_BACKEND_MODE
    _THREAD_BACKEND_MODE = args.backend == "joblib_threading"
    start = entry_time if entry_time is not None else time.perf_counter()
    default_mode = args.settings == "default"
    dask_split = None
    if default_mode and args.backend == "dask":
        from distributed.deploy.utils import nprocesses_nthreads
        dask_split = tuple(int(v) for v in nprocesses_nthreads(args.workers))
        os.environ[SLOT_IDENTITY_ENV] = "thread"
    ray_store = None if args.backend != "ray" else ("ray default" if default_mode else RAY_OBJECT_STORE_MEMORY_BYTES)
    configuration = {"backend": args.backend, "workers": args.workers,
                     "dataset_dir": str(Path(args.dataset_dir).resolve()),
                     "workload": args.workload, "task_manifest": str(Path(args.task_manifest).resolve()),
                     "batches": args.batches, "barrier_timeout_seconds": args.barrier_timeout,
                     "worker_identity_kind": "thread" if (_THREAD_BACKEND_MODE or dask_split) else "process",
                     "ray_object_store_memory_bytes": ray_store,
                     "evidence_label": args.evidence_label,
                     "settings": args.settings,
                     "dask_processes_threads": list(dask_split) if dask_split else None}
    output = {"schema_version": 1, "status": "running", "config": configuration,
              "evidence_label": args.evidence_label, "timings": {}, "batches": [],
              "batch_sidecar_directory": str(batch_directory(args.output).resolve()),
              "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "source_sha256": file_hash(__file__), "config_sha256": canonical_hash(configuration),
              "runtime": {"python": sys.version, "platform": platform.platform(),
                          "hostname": socket.gethostname(), "pid": os.getpid(),
                          "thread_environment_before": configure_cpu_environment(),
                          "thread_environment": {name: os.environ[name] for name in THREAD_ENV},
                          "cpu_only": True, "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
                          "slurm": {key: os.environ.get(key) for key in
                                    ("SLURM_JOB_ID", "SLURM_CPUS_PER_TASK", "SLURM_CPU_BIND", "SLURM_CPU_BIND_LIST", "SLURM_JOB_NODELIST")}}}
    backend = Backend(args.backend, args.workers, args.settings)
    backend.dask_split = dask_split
    slot_processes = dask_split[0] if dask_split else None
    sampler = DriverRSSSampler()
    temporary_root = None
    thread_warning_context = None
    try:
        if args.workers < 1 or args.batches < 1:
            raise ValueError("workers and batches must be positive")
        if args.backend == "serial" and args.workers != 1:
            raise ValueError("serial requires workers=1")
        begin = time.perf_counter()
        manifest = read_json(args.task_manifest)
        tasks = validate_manifest(manifest, args.workload)
        output["task_manifest"] = manifest
        output["task_manifest_sha256"] = file_hash(args.task_manifest)
        output["dataset"] = dataset_provenance(args.dataset_dir, args.workload)
        output["runtime"]["package_versions"] = package_versions()
        output["runtime"]["driver"] = process_snapshot()
        affinity = output["runtime"]["driver"]["affinity"]
        if affinity is not None and args.workers > len(affinity):
            raise ValueError("Requested workers exceed the driver's allowed logical CPU set")
        output["timings"]["input_validation_hashing_seconds"] = time.perf_counter() - begin
        output["measurement_scope"] = {
            "dataset": "same immutable prepared splits; one readonly copy per process (shared by thread workers), no cross-process dataset transfer",
            "startup": "framework import separately; framework construction plus one readiness task per distinct execution worker",
            "data_ready": "all workers ready after synchronized per-process imports and materialized file reads",
            "os_page_cache": "uncontrolled; input hashing reads every dataset file before workers start",
            "task_cpu": "unavailable per thread task; shared_process_cpu_seconds overlaps concurrent task intervals" if _THREAD_BACKEND_MODE else "process CPU delta, including framework/background work within that process",
            "task_memory": "process RSS endpoints and lifetime high-water mark; shared by concurrent thread tasks; not per-task peak or aggregate node memory",
            "automatic_retries": 0,
            "placement": "inherited allocation CPU affinity; no per-worker pinning",
            "persistence": "one immutable sidecar per completed batch; complete main JSON at finalization",
            "ray_object_store": (("Ray default capacity" if default_mode else "256 MiB fixed capacity")
                                 + "; task/results only, no dataset payload") if args.backend == "ray" else None,
            "library_settings": args.settings,
        }
        sampler.start()
        atomic_json(args.output, output)
        begin = time.perf_counter()
        backend.import_framework()
        output["timings"]["framework_import_seconds"] = time.perf_counter() - begin
        temporary_root = Path(tempfile.mkdtemp(prefix="cpu-benchmark-"))
        for phase in ("process_ready", "data_ready"):
            (temporary_root / phase).mkdir()
        begin = time.perf_counter()
        backend.start()
        output["timings"]["backend_construction_seconds"] = time.perf_counter() - begin
        output["process_ready"] = backend.map(barrier_receipt,
            [(str(temporary_root / "process_ready"), args.workers, args.barrier_timeout, "process_ready")
             for _ in range(args.workers)])
        output["timings"]["startup_process_ready_seconds"] = time.perf_counter() - begin
        ready_workers = readiness_identities(output["process_ready"], args.workers, _THREAD_BACKEND_MODE,
                                             slot_processes)
        begin = time.perf_counter()
        output["data_ready"] = backend.map(barrier_receipt,
            [(str(temporary_root / "data_ready"), args.workers, args.barrier_timeout,
              "data_ready", args.dataset_dir) for _ in range(args.workers)])
        output["timings"]["data_ready_seconds"] = time.perf_counter() - begin
        prepared_workers = readiness_identities(output["data_ready"], args.workers, _THREAD_BACKEND_MODE,
                                                slot_processes)
        if prepared_workers != ready_workers:
            raise RuntimeError("Execution workers changed between readiness barriers")
        if any(pool["num_threads"] != 1 for row in output["data_ready"]
               for pool in row["native_threadpools"]):
            raise RuntimeError("A worker native threadpool is not limited to one thread")
        output["timings"]["entry_to_data_ready_seconds"] = time.perf_counter() - start
        atomic_json(args.output, output)
        if _THREAD_BACKEND_MODE:
            thread_warning_context = start_thread_warning_routing()
        initial_quality = None
        for index in range(args.batches):
            begin = time.perf_counter()
            cpu_batch_begin = time.process_time()
            rows = backend.map(execute_task, [(args.dataset_dir, args.workload, task, index) for task in tasks])
            elapsed = time.perf_counter() - begin
            cpu_batch = time.process_time() - cpu_batch_begin
            checks = check_batch(tasks, rows)
            signature = quality_signature(rows)
            parity = None if index == 0 else signature == initial_quality
            if index == 0:
                initial_quality = signature
            batch = {"batch_index": index, "phase": "first" if index == 0 else "resident",
                     "elapsed_seconds": elapsed, "whole_process_cpu_seconds": cpu_batch, "tasks": rows,
                     "validation": {**checks, "quality_matches_first_batch": parity,
                                    "all_dataset_cache_hits": all(row.get("dataset_cache_hit") for row in rows)}}
            output["batches"].append(batch)
            persist_batch(args.output, batch)
            if not checks["all_tasks_ok"] or parity is False:
                raise RuntimeError("Task completeness, execution or deterministic quality check failed")
            if not batch["validation"]["all_dataset_cache_hits"]:
                raise RuntimeError("Task observed a cold worker after the data-ready barrier")
        output["timings"]["first_batch_seconds"] = output["batches"][0]["elapsed_seconds"]
        output["timings"]["resident_batch_seconds"] = [batch["elapsed_seconds"] for batch in output["batches"][1:]]
        output["validation"] = {"dataset_files_stat_unchanged": dataset_unchanged(output["dataset"]),
                                "complete_batches": len(output["batches"]),
                                "cross_backend_quality": "requires comparison with other condition outputs"}
        if not output["validation"]["dataset_files_stat_unchanged"]:
            raise RuntimeError("Dataset files changed during the condition")
        output["status"] = "ok"
    except BaseException:
        output["status"] = "failed"
        output["error"] = traceback.format_exc()
    finally:
        begin = time.perf_counter()
        try:
            backend.close()
        except BaseException:
            output["status"] = "failed"
            output["teardown_error"] = traceback.format_exc()
        output["timings"]["teardown_seconds"] = time.perf_counter() - begin
        if thread_warning_context is not None:
            thread_warning_context.__exit__(None, None, None)
        if temporary_root is not None:
            # Only the exact task-created temporary directory is removed.
            try:
                shutil.rmtree(temporary_root)
            except OSError:
                output["status"] = "failed"
                output["cleanup_error"] = traceback.format_exc()
        output["driver_memory"] = sampler.stop()
        output["timings"]["batch_persistence_seconds"] = [batch.get("persistence_seconds") for batch in output["batches"]]
        output["timings"]["child_entry_to_final_persist_seconds"] = time.perf_counter() - start
        output["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        atomic_json(args.output, output)
    return 0 if output["status"] == "ok" else 1


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=BACKENDS)
    parser.add_argument("--workers", required=True, type=int)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--workload", required=True, choices=WORKLOADS)
    parser.add_argument("--task-manifest", required=True)
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument("--output", required=True)
    parser.add_argument("--barrier-timeout", type=float, default=180.0)
    parser.add_argument("--timeout-seconds", type=float, default=0,
                        help="Whole child-process timeout; 0 leaves time control to the allocation")
    parser.add_argument("--evidence-label", choices=("software_verification", "pilot", "confirmatory"), default="pilot")
    parser.add_argument("--settings", choices=("benchmark", "default"), default="benchmark",
                        help="benchmark: the harness settings behind the paper; default: library defaults at the same scale")
    parser.add_argument("--_child", action="store_true", help=argparse.SUPPRESS)
    return parser


def terminate_tree(process):
    """Terminate only descendants of this freshly spawned benchmark child."""
    import psutil
    try:
        parent = psutil.Process(process.pid)
        children = parent.children(recursive=True)
    except psutil.NoSuchProcess:
        return
    for item in reversed(children):
        try:
            item.terminate()
        except psutil.NoSuchProcess:
            pass
    try:
        parent.terminate()
    except psutil.NoSuchProcess:
        pass
    _, alive = psutil.wait_procs([*children, parent], timeout=5)
    for item in alive:
        try:
            item.kill()
        except psutil.NoSuchProcess:
            pass
    process.wait(timeout=10)


def main(argv=None, entry_time=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = make_parser().parse_args(argv)
    if args._child:
        return run_condition(args, entry_time=entry_time)
    output_path = Path(args.output)
    if output_path.exists():
        raise FileExistsError("Refusing to overwrite an existing condition output: " + str(output_path))
    if batch_directory(output_path).exists():
        raise FileExistsError("Refusing to reuse an existing batch directory: " + str(batch_directory(output_path)))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    configure_cpu_environment()
    begin = time.perf_counter()
    process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *argv, "--_child"])
    timed_out = False
    try:
        returncode = process.wait(timeout=args.timeout_seconds if args.timeout_seconds > 0 else None)
    except subprocess.TimeoutExpired:
        timed_out = True
        terminate_tree(process)
        returncode = process.returncode
    elapsed = time.perf_counter() - begin
    if output_path.exists():
        result = read_json(output_path)
    else:
        result = {"schema_version": 1, "status": "failed", "batches": [],
                  "evidence_label": args.evidence_label,
                  "error": "Child exited before writing a condition result"}
    result["supervisor"] = {"child_pid": process.pid, "child_returncode": returncode,
                            "timed_out": timed_out, "process_lifecycle_seconds": elapsed,
                            "scope": "immediately before child Popen through child exit, including child output persistence; excludes supervisor sidecar recovery and final JSON update"}
    result.setdefault("timings", {})["end_to_end_seconds"] = elapsed
    if timed_out or returncode != 0 or result["status"] != "ok":
        result["status"] = "failed"
        recover_batch_sidecars(output_path, result)
        result["timings"]["batch_persistence_seconds"] = [batch.get("persistence_seconds") for batch in result["batches"]]
    atomic_json(output_path, result)
    print(json.dumps({"status": result["status"], "output": str(output_path.resolve()),
                      "end_to_end_seconds": elapsed}))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    # Import by stable module name: all framework workers then share one real
    # module and its process-local cache instead of cloudpickled __main__ globals.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import benchmark_harness_cputime_settings as _entry
    raise SystemExit(_entry.main(entry_time=MODULE_ENTRY_TIME))
