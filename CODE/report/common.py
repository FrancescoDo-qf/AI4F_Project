"""Shared loader for the report scripts: runs CODE/training_model.py up to its first training cell (settings,
data, model, loss and training functions, refit schedule, sanity checks) plus the benchmark definitions of
section 9, without changing the model code. Results go to RESULTS/ in the repository root (not in git).
The configuration of every run is the one selected by the hyperparameter search (tuning.py, RESULTS/tuning.json),
as in training_model.py with N_TRIALS = 12."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = Path(__file__).resolve().parents[1] / "training_model.py"
ROOT = SRC.parents[1]
RESULTS = ROOT / "RESULTS"
RESULTS.mkdir(exist_ok=True)


def load(threads):
    """Return the namespace of training_model.py (functions, data frame, settings). `threads` = torch CPU
    threads: the values in the scripts are those of the reported runs (results can differ in the last digits
    with other thread counts)."""
    import torch
    torch.set_num_threads(threads)
    plt.show = lambda *a, **k: plt.close("all")          # no plot windows
    text = SRC.read_text()
    g = {"__name__": "__main__", "__file__": str(SRC)}
    head = text[:text.index("### First training: validation 2024")]
    bench = text[text.index("#_______________________________ 9. BENCHMARKS"):text.index("### Check: comparable size")]
    exec(compile(head, str(SRC), "exec"), g)
    exec(compile(bench, str(SRC), "exec"), g)
    return g


def naive_mae(g, part):
    """MAE of the naive benchmark on the rows of `part`."""
    return float(abs(g["naive"](part) - part[g["PRICE"]].to_numpy()).mean())


def append(name, record):
    """Append one result record to RESULTS/<name> (json lines; the last record per key counts)."""
    with open(RESULTS / name, "a") as f:
        f.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)


def config():
    """Model and training arguments of the configuration selected by tuning.py (RESULTS/tuning.json), in the form
    training_model.py builds them in its objective (section 10): (model_args, train_args)."""
    path = RESULTS / "tuning.json"
    if not path.exists():
        raise SystemExit("RESULTS/tuning.json missing: run CODE/report/tuning.py first")
    p = json.load(open(path))["selected"]
    model_args = {"a_args": {"channels": p["channels_a"], "dropout": p["dropout"]},
                  "b_args": {"hidden": p["hidden_b"], "dropout": p["dropout"]}}
    return model_args, {"lr": p["lr"], "lam": p["lam"]}
