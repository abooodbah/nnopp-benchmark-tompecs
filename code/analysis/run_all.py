"""Run every metric script in dependency order, then build metrics.json and METRICS.md.

Usage: python -I run_all.py
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["gpu_performance.py", "gpu_energy.py", "gpu_support_states.py", "cpu_metrics.py",
         "complexity_evidence.py", "build_report.py"]

for name in ORDER:
    print(f"== {name}", flush=True)
    subprocess.run([sys.executable, "-I", os.path.join(HERE, name)], check=True, cwd=HERE)
