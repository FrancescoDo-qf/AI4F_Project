"""Hyperparameter search on the validation years 2022-2024 only (the test period is not touched).

    python CODE/report/tuning.py [n_trials]          # default 12

Runs training_model.py up to section 12 with N_TRIALS = n_trials: the Optuna search of section 10 (trial 0 = the
default configuration, then n_trials - 1 configurations chosen by the TPE sampler, seed 123, one validation run each)
and the check of the selected configuration over seeds 123, 1 and 2. Stops before the test (section 12).
Writes RESULTS/tuning_trials.csv (all trials, best first) and RESULTS/tuning.json (selected configuration, seeds).
About 2 hours on a laptop CPU for 12 trials. run_all.py runs it first unless RESULTS/tuning.json exists.
"""
import json
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS, SRC

n_trials = int(sys.argv[1]) if len(sys.argv) > 1 else 12
plt.show = lambda *a, **k: plt.close("all")
text = SRC.read_text()
text, n = re.subn(r"\nN_TRIALS = \d+\n", f"\nN_TRIALS = {n_trials}\n", text)
assert n == 1, "N_TRIALS setting not found in training_model.py"
head = text[:text.index("#___________________________12. FINAL REFIT AND TEST")]
g = {"__name__": "__main__", "__file__": str(SRC)}
exec(compile(head, str(SRC), "exec"), g)

study = g["study"]
trials = study.trials_dataframe(attrs=("number", "value", "params")).sort_values("value")
trials.to_csv(RESULTS / "tuning_trials.csv", index=False)
out = {"n_trials": n_trials, "selected": study.best_params, "selected_trial": study.best_trial.number,
       "selected_rmae_seed123": study.best_value, "selected_rmae_seeds_123_1_2": [float(x) for x in g["seed_rel"]]}
json.dump(out, open(RESULTS / "tuning.json", "w"), indent=1)
print(trials.round(4).to_string(index=False))
print(json.dumps(out))
