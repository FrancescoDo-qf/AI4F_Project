"""Learned supply curves of the first test refit (needs `test.py c 1` first): for each chosen day, 18:00 local
time, the price read on the curve for residual loads from -10 to 80 GW with the other inputs of that hour held
fixed, and the point the model used (residual load from Network A, actual price). Writes RESULTS/supply_curves.json.

    python CODE/report/supply_curves.py
"""
import json

from common import RESULTS, config, load

DAYS = ["2021-06-16", "2022-08-24", "2023-06-21", "2024-06-19", "2024-12-12"]
HOUR = 18
g = load(4)
import torch
np, pd, df = g["np"], g["pd"], g["df"]
loader, _, info = g["make_tensors"](df, g["TEST_START"], g["END"])      # same training days as the first refit
net = g["MeritOrderNet"](len(g["A_COLS"]), len(g["B_COLS"]), info, **config()[0])
net.load_state_dict(torch.load(RESULTS / "network_C_first_test_refit.pt")["weights"])
net.eval()
xa, xb, phys, _, y_p, m = loader.dataset.tensors
train = df[df["day_D"] < g["TEST_START"]]
days_tr = np.sort(train["day_D"].unique())
grid = torch.linspace(-10, 80, 181).view(1, 1, -1)
out = {"grid": grid.flatten().tolist(), "curves": {}}
for d in DAYS:
    row = train[(train["day_D"] == pd.Timestamp(d)) & (train["hour_local"] == HOUR)].iloc[0]
    i, h = np.searchsorted(days_tr, row["day_D"].to_datetime64()), int(row["hour_index"])
    with torch.no_grad():
        curve = net.b(xb[i:i + 1, :, h:h + 1].expand(-1, -1, 181), grid, phys[i:i + 1, 4:5, h:h + 1].expand(-1, -1, 181))
        rl = phys[i, 0, h] - (net.a(xa[i:i + 1], m[i:i + 1])[0, :, h] * phys[i, 1:4, h]).sum()
    out["curves"][d] = {"curve": curve.flatten().tolist(), "rl": float(rl), "price": float(y_p[i, 0, h]),
                        "gas": float(row["ttf_eur_mwh"])}
json.dump(out, open(RESULTS / "supply_curves.json", "w"))
print({d: (round(v["rl"], 1), v["price"], v["gas"]) for d, v in out["curves"].items()})
