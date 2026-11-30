#!/usr/bin/env python3
"""10 Hz GPU power log: runs nvidia-smi -lms 100 and writes every line with the host clock in ns.

usage: power_log.py OUT.csv   (runs until SIGTERM; each line is flushed as it arrives)
columns: host_ns, nvsmi_timestamp, gpu_index, power_w
"""
import signal
import subprocess
import sys
import time

out = open(sys.argv[1], "w", buffering=1)
out.write("host_ns,nvsmi_timestamp,gpu_index,power_w\n")
proc = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,power.draw", "--format=csv,noheader,nounits",
                         "-lms", "100"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, bufsize=1)


def stop(*_):
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
    out.close()
    sys.exit(0)


signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
for line in proc.stdout:
    t = time.time_ns()
    parts = [p.strip() for p in line.strip().split(",")]
    if len(parts) == 3:
        out.write(f"{t},{parts[0]},{parts[1]},{parts[2]}\n")
    else:
        out.write(f"{t},#,{line.strip()},\n")
stop()
