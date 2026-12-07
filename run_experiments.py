"""
Regenerate every table and figure from the raw nflverse files.

    python run_experiments.py              # full pipeline (~3 min on a laptop)
    python run_experiments.py --figures    # only redraw figures from saved CSVs

Steps:
  1. src/data_import.py  raw season CSVs -> data/player_stats_all.csv
                         (downloads any season missing from data/raw/)
  2. src/build_data.py   -> data/model_table.csv (+ train/val/test.csv), primary split
  3. src/baseline.py     -> results/tables/baseline_*.csv
  4. src/experiments.py  -> results/tables, results/latex, results/predictions
  5. src/breakout.py     -> results/tables/breakout_*.csv
  6. src/figures.py      -> figures/
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ["data_import.py", "build_data.py", "baseline.py", "experiments.py", "breakout.py",
         "figures.py"]

if __name__ == "__main__":
    steps = STEPS[-1:] if "--figures" in sys.argv else STEPS
    for script in steps:
        print(f"\n=== {script} ===", flush=True)
        subprocess.run([sys.executable, str(ROOT / "src" / script)], cwd=ROOT, check=True)
