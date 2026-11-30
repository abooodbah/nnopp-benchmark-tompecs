"""Derive benchmark_harness_cputime.py from the CPU study's harness by adding whole-process CPU time per batch.

The change: each batch records time.process_time() before and after backend.map. process_time counts every
thread of the process, so for the joblib threading backend it is the CPU time of all thread tasks in that batch,
the quantity the original study could not attribute per task. The entry point imports this module (not the original) by its own name. Nothing else changes.
Usage: python make_cpu_harness.py <original benchmark_harness.py> <output path>
"""
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
s = src.read_text(encoding="utf-8")
old_a = """            begin = time.perf_counter()
            rows = backend.map(execute_task, [(args.dataset_dir, args.workload, task, index) for task in tasks])
            elapsed = time.perf_counter() - begin"""
new_a = """            begin = time.perf_counter()
            cpu_batch_begin = time.process_time()
            rows = backend.map(execute_task, [(args.dataset_dir, args.workload, task, index) for task in tasks])
            elapsed = time.perf_counter() - begin
            cpu_batch = time.process_time() - cpu_batch_begin"""
old_b = """                     "elapsed_seconds": elapsed, "tasks": rows,"""
new_b = """                     "elapsed_seconds": elapsed, "whole_process_cpu_seconds": cpu_batch, "tasks": rows,"""
old_c = "    import benchmark_harness as _entry"
new_c = "    import benchmark_harness_cputime as _entry"
for o, n in ((old_a, new_a), (old_b, new_b), (old_c, new_c)):
    assert s.count(o) == 1, o[:60]
    s = s.replace(o, n)
dst.write_text(s, encoding="utf-8")
print("written", dst)
