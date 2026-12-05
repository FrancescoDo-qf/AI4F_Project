"""Test period 1 Jan 2025 - 31 Oct 2026, default configuration, seed 123, epochs chosen on 2024 (as section 12-14
of training_model.py), with the configuration selected by tuning.py.

    python CODE/report/test.py <job> <months>

job: c (our model; also the oracle, Network A vs TSO and, for months = 1, the first refit for the supply curves),
     gen (generic TCN), lam0 (without the capacity-factor loss), simple (naive and LEAR).
Writes RESULTS/test.jsonl and the hourly forecasts RESULTS/test_<job>_<months>.csv.gz.
"""
import sys
import time

from common import RESULTS, append, config, load

job, months = sys.argv[1], int(sys.argv[2])
g = load(1)
import torch
np, df, PRICE, TECH = g["np"], g["df"], g["PRICE"], g["TECH"]
TS, END = g["TEST_START"], g["END"]
test = df[df["day_D"] >= TS]
t0 = time.perf_counter()
rec = {"job": job, "months": months}
if job == "simple":
    lp = g["lear_refit"](df, TS, END, months)
    out = lp[["day_D", "hour_local", PRICE]].assign(lear=lp["pred"], naive=g["naive"](test))
    assert out.index.equals(test.index)
    rec["mae"] = {"LEAR": float((out.lear - out[PRICE]).abs().mean()),
                  "Naive": float((out.naive - out[PRICE]).abs().mean())}
else:
    M, T = config()                                 # selected configuration
    no_cf = {**T, "lam": 0.0, "eval_train": False}
    kw = {"c": dict(model_args=M, train_args={**T, "eval_train": False}),
          "gen": dict(model_cls=g["GenericTCN"], model_args=M["a_args"], train_args=no_cf),
          "lam0": dict(model_args=M, train_args=no_cf)}[job]
    pred, models, epochs, _ = g["forecast"](df, TS, END, months=months, **kw)
    assert pred.index.equals(test.index)
    rec["epochs"] = int(epochs)
    rec["mae"] = float((pred["pred"] - pred[PRICE]).abs().mean())
    out = pred
    if job == "c":
        rec["oracle_mae"] = float((pred["pred_oracle"] - pred[PRICE]).abs().mean())
        _, cf_mae, by_tech = g["scores"](pred)
        rec["cf_mae"], rec["cf_by_tech"] = float(cf_mae), by_tech.round(4).tolist()
        tt = df.loc[pred.index]
        gen_a = 1000 * sum(pred[f"cf_{k}_pred"] * tt[f"cap_{k}_phys"] for k in TECH).to_numpy()
        actual = tt[[f"gen_{k}_mw" for k in TECH]].sum(axis=1).to_numpy()
        tso = tt[[f"bench_tso_{k}_mw" for k in TECH]].sum(axis=1, min_count=len(TECH)).to_numpy()
        v = np.isfinite(tso)
        rec["gen_mae_A_MW"] = float(np.abs(gen_a - actual)[v].mean())
        rec["gen_mae_TSO_MW"] = float(np.abs(tso - actual)[v].mean())
        rec["gen_hours"] = int(v.sum())
        if months == 1:
            # First refit of the test period (trained on all days before 2025), for the supply-curve figure
            torch.save({"weights": models[0].state_dict()}, RESULTS / "network_C_first_test_refit.pt")
    else:
        out = pred[["pred"]]
out.to_csv(RESULTS / f"test_{job}_{months}.csv.gz")
rec["minutes"] = (time.perf_counter() - t0) / 60
append("test.jsonl", rec)
