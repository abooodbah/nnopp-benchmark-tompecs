"""Per-node GPU power sampler with a marked measurement window.

One instance runs on each node (local rank 0). It polls nvidia-smi every 250 ms for every GPU on the node and stamps
each line with the host clock. The caller marks the start and end of the measured training steps. summary() returns
mean node power over the measured steps (steps window) and over the whole sampled run (run window), summed over the
GPUs the job used on that node. No node's power is inferred from another node's.
"""
import subprocess
import threading
import time


class NodePower:
    def __init__(self, interval_ms=250):
        self.samples = []  # (host_time, gpu_index, watts)
        self.t_start = None
        self.t_end = None
        self.status = "absent"
        self._proc = None
        self._thread = None
        try:
            self._proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=index,power.draw", "--format=csv,noheader,nounits",
                 "-lms", str(interval_ms)],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
            self.status = "sampling"
            self._thread = threading.Thread(target=self._read, daemon=True)
            self._thread.start()
        except (FileNotFoundError, OSError):
            self.status = "absent"

    def _read(self):
        for line in self._proc.stdout:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 2:
                continue
            try:
                self.samples.append((time.time(), int(parts[0]), float(parts[1])))
            except ValueError:
                continue

    def mark_start(self):
        self.t_start = time.time()

    def mark_end(self):
        self.t_end = time.time()

    def stop(self):
        if self._proc is not None:
            time.sleep(0.6)  # let the last poll after mark_end arrive
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._thread is not None:
            self._thread.join(timeout=5)

    @staticmethod
    def _node_mean(rows, gpus):
        per = {}
        for _, idx, w in rows:
            if idx in gpus:
                per.setdefault(idx, []).append(w)
        if len(per) != len(gpus):
            return None, per
        return sum(sum(v) / len(v) for v in per.values()), per

    def summary(self, active_gpus):
        gpus = set(range(active_gpus))
        out = {"status": self.status, "active_gpus": active_gpus, "window_start": self.t_start,
               "window_end": self.t_end, "poll_interval_ms": 250}
        if self.status != "sampling" or not self.samples:
            out["status"] = "no_samples" if self.status == "sampling" else self.status
            return out
        run_w, run_per = self._node_mean(self.samples, gpus)
        win = [s for s in self.samples if self.t_start is not None and self.t_start <= s[0] <= self.t_end]
        steps_w, steps_per = self._node_mean(win, gpus)
        out.update(status="captured" if steps_w is not None else "window_too_short",
                   run_node_w=run_w, steps_node_w=steps_w,
                   run_samples_per_gpu=min((len(v) for v in run_per.values()), default=0),
                   steps_samples_per_gpu=min((len(v) for v in steps_per.values()), default=0),
                   run_window_s=self.samples[-1][0] - self.samples[0][0],
                   steps_window_s=(self.t_end - self.t_start) if self.t_start and self.t_end else None)
        return out
