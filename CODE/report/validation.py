"""Validation years 2022-2024 only (the test period is not touched), configuration selected by tuning.py.

    python CODE/report/validation.py <job> <months>

job: c     our model, seed 123 (also chooses the epochs used by `curves`)
     c_s1  our model, seed 1        c_s2  our model, seed 2
     gen   generic TCN              lam0  our model without the capacity-factor loss
     lear  LEAR                     gen_skip  generic TCN with the linear price level of Network B
     curves  learning curves of the refit models themselves (needs `c` with months = 1 first)
months: refit frequency, 1, 2, 3 or 12. Writes RESULTS/validation.jsonl (curves: RESULTS/curves_<months>.json).
"""
import json
import sys
import time

from common import RESULTS, append, config, load, naive_mae

job, months = sys.argv[1], int(sys.argv[2])
THREADS = {"c": 2, "curves": 2, "gen_skip": 4}.get(job, 1)
g = load(THREADS)
import torch
nn = torch.nn
np, df, PRICE, YEARS = g["np"], g["df"], g["PRICE"], g["VAL_YEARS"]
M, T = config()                                     # selected configuration (as final_model_args, final_train_args)
no_cf = {**T, "lam": 0.0, "eval_train": False}


class GenericTCNSkip(g["GenericTCN"]):
    """Generic TCN plus the linear path of Network B: level = training mean + linear layer of the B inputs
    (started at zero). Used only for the ablation 'generic TCN + linear level'."""
    def __init__(self, n_a, n_b, info, **tcn_args):
        super().__init__(n_a, n_b, info, **tcn_args)
        self.skip = nn.Conv1d(n_b, 1, kernel_size=1)
        nn.init.zeros_(self.skip.weight)
        nn.init.zeros_(self.skip.bias)

    def forward(self, xa, xb, phys, mask, cf=None):
        price, cf0 = super().forward(xa, xb, phys, mask, cf)
        return price + self.price_scale * self.skip(xb) * mask.unsqueeze(1), cf0


t0 = time.perf_counter()
naive = {str(y): naive_mae(g, df[df["day_D"].dt.year == y]) for y in YEARS}

if job == "curves":
    # Train each refit model exactly as refit() does (same seed, data, epochs) but record the training error and
    # the error on the block it forecasts after every epoch, 20 epochs beyond the chosen number. The forecast is
    # still the model at the chosen number of epochs. Curves = hour-weighted mean of MAE / naive MAE.
    rec = [r for r in map(json.loads, open(RESULTS / "validation.jsonl")) if r["job"] == "c" and r["months"] == 1][-1]
    out = {}
    for year in YEARS:
        E = rec["epochs"][str(year)]
        n_ep = E + 20
        tr_c, va_c, w_sum, mae_E = np.zeros(n_ep), np.zeros(n_ep), 0.0, 0.0
        for cut, nxt in g["refit_blocks"](f"{year}-01-01", f"{year + 1}-01-01", months):
            loader, data, info = g["make_tensors"](df, cut, nxt, seed=123)
            torch.manual_seed(123)
            model = g["MeritOrderNet"](len(g["A_COLS"]), len(g["B_COLS"]), info, **M)
            _, hist, _ = g["train_model"](model, loader, data, info, max_epochs=n_ep, patience=None, **T)
            w = float(data[5].sum())
            tr_d, va_d = df[df["day_D"] < cut], df[(df["day_D"] >= cut) & (df["day_D"] < nxt)]
            tr_c += w * np.array(hist["price_train"]) / naive_mae(g, tr_d)
            va_c += w * np.array(hist["price_val"]) / naive_mae(g, va_d)
            mae_E += w * hist["price_val"][E - 1]
            w_sum += w
        out[str(year)] = {"train": (tr_c / w_sum).tolist(), "val": (va_c / w_sum).tolist(), "epochs": E,
                          "mae_at_E": mae_E / w_sum}
        print(year, "MAE at the chosen epoch", round(mae_E / w_sum, 2), flush=True)
    json.dump(out, open(RESULTS / f"curves_{months}.json", "w"))
    sys.exit()

if job == "lear":
    mae = {str(y): float((lambda p: (p["pred"] - p[PRICE]).abs().mean())(
        g["lear_refit"](df, f"{y}-01-01", f"{y + 1}-01-01", months))) for y in YEARS}
    epochs = {}
else:
    sel = {**T, "eval_train": False}
    kw = {"c": dict(seed=123, model_args=M, train_args=sel),
          "c_s1": dict(seed=1, model_args=M, train_args=sel),
          "c_s2": dict(seed=2, model_args=M, train_args=sel),
          "gen": dict(model_cls=g["GenericTCN"], model_args=M["a_args"], train_args=no_cf),
          "gen_skip": dict(model_cls=GenericTCNSkip, model_args=M["a_args"], train_args=no_cf),
          "lam0": dict(model_args=M, train_args=no_cf)}[job]
    res, _ = g["run_windows"](df, plot=False, months=months, **kw)
    mae = {str(y): float(res.loc[y, "price_mae"]) for y in YEARS}
    epochs = {str(y): int(res.loc[y, "best_epoch"]) for y in YEARS}
append("validation.jsonl", {"job": job, "months": months, "mae": mae, "epochs": epochs, "naive": naive,
                            "rmae": float(np.mean([mae[y] / naive[y] for y in mae])),
                            "minutes": (time.perf_counter() - t0) / 60})
