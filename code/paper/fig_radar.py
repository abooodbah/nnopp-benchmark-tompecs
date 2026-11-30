"""Fig. 6: one radar per solution of Table IX (design 6C).

Runs after v2_metrics.py: refreshes figures/radar_candidates/scorecard_data.json from NUMBERS_v2.json, draws design 6C
(make_design6.py checks every drawn value against Table IX and stops on a mismatch), and copies it to
figures/fig_radar.pdf and .png.
"""
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[2] / "paper_values"
CAND = Path(__file__).resolve().parent
subprocess.run([sys.executable, str(CAND / "build_scorecard_data.py")], check=True, stdout=subprocess.DEVNULL)
subprocess.run([sys.executable, str(CAND / "make_design6.py"), "C"], check=True,
               cwd=CAND)
for ext in ("pdf", "png"):
    shutil.copy(CAND / f"design6_C.{ext}", HERE / "figures" / f"fig_radar.{ext}")
print("written", HERE / "figures" / "fig_radar.pdf")
