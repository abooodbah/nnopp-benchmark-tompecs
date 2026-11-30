"""Usefulness per method: what each CPU library resolves to when the user sets no worker count.

Run on the compute node, inside the job's allocation, with the same venv and thread limits as the benchmark.
Writes a JSON record (argv[1]) and a shell file (argv[2]) with one DEF_<backend>=<workers> line per backend.
Starts each library's default executor once: joblib with n_jobs=-1 (loky and threading), a bare dask LocalCluster(),
and a bare ray.init(). Nothing else is set.

The first version created the LocalCluster at module level, without a __main__ guard, so the
dask worker processes re-imported that file and the nanny failed to start (jobs 3603515, 3603517, 3603518, 7 s each).
Now everything runs under the guard, each library is probed separately, and an error is recorded, not raised. For dask
the sizing function LocalCluster itself calls (distributed.deploy.utils.nprocesses_nthreads) is recorded as well.
"""
import json
import os
import sys
import time
import traceback


def task(i):
    import threading
    return os.getpid(), threading.get_ident()


def main():
    rec = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": os.uname().nodename,
           "os_cpu_count": os.cpu_count(), "affinity": len(os.sched_getaffinity(0)),
           "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"), "errors": {}}
    try:
        import joblib
        from joblib import Parallel, delayed, parallel_config
        rec["joblib_version"] = joblib.__version__
        rec["joblib_cpu_count"] = joblib.cpu_count()
        for backend in ("loky", "threading"):
            with parallel_config(backend=backend):
                n = joblib.effective_n_jobs(-1)
            with Parallel(n_jobs=-1, backend=backend) as par:
                ids = par(delayed(task)(i) for i in range(4 * n))
            rec[f"joblib_{backend}_effective_n_jobs"] = n
            rec[f"joblib_{backend}_distinct_workers_seen"] = len(set(ids if backend == "threading" else [p for p, _ in ids]))
        from joblib.externals.loky import get_reusable_executor
        get_reusable_executor().shutdown(wait=True, kill_workers=True)
    except Exception:
        rec["errors"]["joblib"] = traceback.format_exc()[-2000:]
    try:
        import dask
        import dask.system
        import distributed
        from distributed import LocalCluster
        from distributed.deploy.utils import nprocesses_nthreads
        rec["dask_version"] = dask.__version__
        rec["distributed_version"] = distributed.__version__
        rec["dask_system_cpu_count"] = dask.system.CPU_COUNT
        rec["dask_nprocesses_nthreads"] = list(nprocesses_nthreads())
        t0 = time.time()
        cluster = LocalCluster(dashboard_address=None)
        workers = cluster.scheduler_info.get("workers", {})
        rec["dask_localcluster_n_workers"] = len(workers)
        rec["dask_localcluster_threads_per_worker"] = sorted({w.get("nthreads") for w in workers.values()})
        rec["dask_localcluster_total_threads"] = sum(w.get("nthreads", 0) for w in workers.values())
        rec["dask_localcluster_start_s"] = time.time() - t0
        cluster.close()
    except Exception:
        rec["errors"]["dask"] = traceback.format_exc()[-2000:]
    try:
        import ray
        rec["ray_version"] = ray.__version__
        t0 = time.time()
        ray.init(include_dashboard=False, log_to_driver=False)
        rec["ray_init_cluster_cpus"] = ray.cluster_resources().get("CPU")
        rec["ray_init_start_s"] = time.time() - t0
        ray.shutdown()
    except Exception:
        rec["errors"]["ray"] = traceback.format_exc()[-2000:]

    # Worker counts the harness runs as each library's untested default. The harness gives every worker one thread
    # (dask threads_per_worker=1), so for dask the default is run with the default's total task slots.
    dask_slots = rec.get("dask_localcluster_total_threads")
    if not dask_slots and rec.get("dask_nprocesses_nthreads"):
        p, t = rec["dask_nprocesses_nthreads"]
        dask_slots = p * t
    dflt = {"joblib": rec.get("joblib_loky_effective_n_jobs"), "joblib_threading": rec.get("joblib_threading_effective_n_jobs"),
            "dask": dask_slots, "ray": int(rec["ray_init_cluster_cpus"]) if rec.get("ray_init_cluster_cpus") else None}
    rec["harness_default_workers"] = dflt
    rec["dask_note"] = ("bare LocalCluster() gave %s processes x %s threads (nprocesses_nthreads: %s); the harness runs "
                        "dask with one thread per worker process, so the default is run as %s single-thread workers "
                        "(the same task slots)" % (rec.get("dask_localcluster_n_workers"),
                                                   rec.get("dask_localcluster_threads_per_worker"),
                                                   rec.get("dask_nprocesses_nthreads"), dask_slots))
    json.dump(rec, open(sys.argv[1], "w"), indent=1)
    print(json.dumps(rec, indent=1))
    if any(v is None for v in dflt.values()):
        print("probe incomplete:", dflt)
        return 1
    with open(sys.argv[2], "w") as f:
        for k, v in dflt.items():
            f.write(f"DEF_{k}={int(v)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
