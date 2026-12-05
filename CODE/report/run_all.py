"""Run every job behind the report's numbers, one after the other, then print the numbers and draw the figures.

    python CODE/report/run_all.py            # validation, test, supply curves, results, background
    python CODE/report/run_all.py --parallel 4   # up to 4 jobs at a time (same results, less waiting)

Needs the data in DATA/interim and DATA/processed (README, Option 1). First the hyperparameter search
(tuning.py, about 2 hours, skipped if RESULTS/tuning.json exists), then about 3 hours of CPU time;
with --parallel 4 about 1 hour on a laptop. Logs in RESULTS/logs/. Outputs in RESULTS/ (see results.py).
"""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOGS = HERE.parents[1] / "RESULTS" / "logs"
LOGS.mkdir(parents=True, exist_ok=True)
workers = int(sys.argv[sys.argv.index("--parallel") + 1]) if "--parallel" in sys.argv else 1


def run(script, *args):
    name = "_".join([Path(script).stem, *args])
    with open(LOGS / f"{name}.log", "w") as log:
        code = subprocess.run([sys.executable, str(HERE / script), *args], cwd=HERE, stdout=log,
                              stderr=subprocess.STDOUT).returncode
    print(f"{name}: {'ok' if code == 0 else f'FAILED (see {LOGS / name}.log)'}", flush=True)
    if code:
        raise SystemExit(code)


def stage(jobs):
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda j: run(*j), jobs))


# 0. hyperparameter search (validation only): selects the configuration all other runs use
if not (HERE.parents[1] / "RESULTS" / "tuning.json").exists():
    stage([("tuning.py",)])
# 1. our model, seed 123, monthly: chooses the epochs that the refit curves reuse
stage([("validation.py", "c", "1")])
# 2. everything else is independent
stage([("validation.py", "c", "2")]
      + [("validation.py", j, m) for m in ("1", "2") for j in ("c_s1", "c_s2", "gen", "lam0", "lear")]
      + [("validation.py", "gen_skip", "1")]
      + [("validation.py", "curves", m) for m in ("1", "2", "3", "12")]
      + [("test.py", j, m) for m in ("1", "2") for j in ("c", "gen", "lam0", "simple")]
      + [("background.py",)])
# 3. figures and numbers
stage([("supply_curves.py",)])
stage([("results.py",)])
print("Done: numbers in", LOGS / "results.log", "and figures in", HERE.parents[1] / "RESULTS" / "figures")
