"""Numbers and figures of Sections 6 and 7 of the report, from the outputs of validation.py, test.py and
supply_curves.py in RESULTS/. Needs only numpy, pandas and matplotlib (no model code).

    python CODE/report/results.py

Prints the validation and test tables, the refit-frequency table, RMSE, Diebold-Mariano tests, errors by year,
month and hour, and writes RESULTS/figures/learning_curves.pdf, error_by_month.pdf and supply_curves.pdf.
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUN = Path(__file__).resolve().parents[2] / "RESULTS"
OUT = RUN / "figures"
OUT.mkdir(exist_ok=True)
P = "price_DE_LU"
YEARS = ["2022", "2023", "2024"]

# colours: categorical slots of the validated palette, in fixed order; ramp for the refit frequency
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]   # light -> dark = refit less -> more often
TEXT, TEXT2, GRID, AXIS, NAIVE = "#191919", "#666666", "#e6e6e6", "#999999", "#b5b5b5"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": AXIS, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.linewidth": 0.6, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})


def jl(name):
    return [json.loads(l) for l in open(RUN / name)]


# ---------------------------------------------------------------------------------------------- validation
V = {(r["job"], r["months"]): r for r in jl("validation.jsonl")}   # last record per job and refit frequency
naive = {y: V[("c", 1)]["naive"][y] for y in YEARS}


def rel(mae):
    return float(np.mean([mae[y] / naive[y] for y in YEARS]))


print("== VALIDATION (MAE per year, rMAE = mean over years of MAE / naive MAE)")
for m in (1, 2):
    rows = {"Naive": dict(naive), "LEAR": V[("lear", m)]["mae"], "Generic TCN": V[("gen", m)]["mae"],
            "lambda=0": V[("lam0", m)]["mae"]}
    seeds = [V[(j, m)]["mae"] for j in ("c", "c_s1", "c_s2")]
    rows["C (3-seed mean)"] = {y: float(np.mean([s[y] for s in seeds])) for y in YEARS}
    rows["C (seed 123)"] = seeds[0]
    if m == 1:
        rows["Generic + linear level"] = V[("gen_skip", 1)]["mae"]
    print(f"-- refit every {m} month(s)")
    for k, v in rows.items():
        print(f"   {k:24s} " + " / ".join(f"{v[y]:6.2f}" for y in YEARS) + f"   rMAE {rel(v):.3f}")
    r = [rel(s) for s in seeds]
    print(f"   C per seed {', '.join(f'{x:.3f}' for x in r)};  mean {np.mean(r):.3f}  sd {np.std(r, ddof=1):.3f}")
    print("   epochs per seed (2022/23/24): 123", list(V[("c", m)]["epochs"].values()),
          "| 1", list(V[("c_s1", m)]["epochs"].values()), "| 2", list(V[("c_s2", m)]["epochs"].values()))

print("== REFIT FREQUENCY (C, seed 123, MAE at the fixed number of epochs)")
CUR = {m: json.load(open(RUN / f"curves_{m}.json")) for m in (12, 3, 2, 1)}
for m in (12, 3, 2, 1):
    mae = {y: CUR[m][y]["mae_at_E"] for y in YEARS}
    gap = {y: CUR[m][y]["val"][CUR[m][y]["epochs"] - 1] - CUR[m][y]["train"][CUR[m][y]["epochs"] - 1] for y in YEARS}
    print(f"   every {m:2d} months  " + " / ".join(f"{mae[y]:6.2f}" for y in YEARS) + f"   rMAE {rel(mae):.3f}"
          + "   gap " + " / ".join(f"{gap[y]:.2f}" for y in YEARS))

# ---------------------------------------------------------------------------------------------- test
T = {(r["job"], r["months"]): r for r in jl("test.jsonl")}
print("== TEST, MAE (rMAE) by refit frequency, seed 123")
for m in (1, 2):
    if all((j, m) in T for j in ("simple", "gen", "lam0", "c")):
        t = {"Naive": T[("simple", m)]["mae"]["Naive"], "LEAR": T[("simple", m)]["mae"]["LEAR"],
             "Generic TCN": T[("gen", m)]["mae"], "C, lambda=0": T[("lam0", m)]["mae"], "C": T[("c", m)]["mae"]}
        print(f"   every {m} month(s): " + ", ".join(f"{k} {v:.2f} ({v / t['Naive']:.3f})" for k, v in t.items()))
c = pd.read_csv(RUN / "test_c_1.csv.gz", parse_dates=["day_D"], index_col=0)
s = pd.read_csv(RUN / "test_simple_1.csv.gz", parse_dates=["day_D"], index_col=0)
g = pd.read_csv(RUN / "test_gen_1.csv.gz", index_col=0)
l0 = pd.read_csv(RUN / "test_lam0_1.csv.gz", index_col=0)
assert c.index.equals(s.index) and c.index.equals(g.index) and c.index.equals(l0.index)
assert (c[P].to_numpy() == s[P].to_numpy()).all()
pred = {"Naive": s["naive"], "LEAR": s["lear"], "Generic TCN": g["pred"], "C, lambda=0": l0["pred"], "C": c["pred"]}
err = pd.DataFrame({k: v.to_numpy() - c[P].to_numpy() for k, v in pred.items()}, index=c.index)
ae = err.abs()
print(f"== TEST ({len(c)} hours, {c['day_D'].nunique()} days, seed 123, refit every month)")
for k in err:
    print(f"   {k:14s} MAE {ae[k].mean():6.2f}  rMAE {ae[k].mean() / ae['Naive'].mean():.3f}  RMSE {np.sqrt((err[k] ** 2).mean()):6.2f}")


def dm(a, b):
    """Diebold-Mariano on daily mean absolute errors; H1: model a is more accurate than model b (one-sided p)."""
    d = (ae[b].groupby(c["day_D"]).mean() - ae[a].groupby(c["day_D"]).mean()).to_numpy()
    t = d.mean() / math.sqrt(d.var(ddof=1) / len(d))
    return t, 0.5 * math.erfc(t / math.sqrt(2))


print("   Diebold-Mariano, daily mean absolute errors, one-sided (H1: first model is more accurate):")
for a, b in [("C", "LEAR"), ("C", "Generic TCN"), ("C", "Naive"), ("C, lambda=0", "LEAR"), ("C, lambda=0", "Generic TCN"),
             ("C, lambda=0", "C"), ("C", "C, lambda=0")]:
    t, p = dm(a, b)
    print(f"      {a:12s} vs {b:12s} t = {t:6.2f}  p = {p:.4f}")
yr = c["day_D"].dt.year
print("   MAE by year:\n" + ae.groupby(yr).mean().round(2).to_string())
mon = c["day_D"].dt.to_period("M")
by_m = ae.groupby(mon).mean()
bias = err["C"].groupby(mon).mean()
price_m = c[P].groupby(mon).mean()
print(f"   C bias negative in {(bias < 0).sum()} of {len(bias)} months; worst:",
      bias.sort_values().head(4).round(1).to_dict(), "| months where C beats LEAR:", int((by_m["C"] < by_m["LEAR"]).sum()))
print("   bias by month:", bias.round(1).to_dict())
print("   mean price by month:", price_m.round(0).to_dict())
top = c[P] >= c[P].quantile(0.95)
print(f"   hours in the top 5 % of prices (>= {c[P].quantile(0.95):.0f}): bias C {err.loc[top, 'C'].mean():.1f}, "
      f"LEAR {err.loc[top, 'LEAR'].mean():.1f}; negative-price hours {int((c[P] < 0).sum())}, "
      f"C predicts < 0 in {100 * ((c['pred'] < 0) & (c[P] < 0)).sum() / (c[P] < 0).sum():.0f} %")
by_h = ae["C"].groupby(c["hour_local"]).mean()
print("   C MAE by local hour: worst", by_h.sort_values().tail(3).round(1).to_dict(), "best", by_h.sort_values().head(3).round(1).to_dict())
for r in T.values():
    if r["job"] == "c":
        print(f"   C refit {r['months']}: {r['minutes']:.1f} min, MAE {r['mae']:.2f} oracle {r['oracle_mae']:.2f} CF MAE {r['cf_mae']:.4f} {r['cf_by_tech']} "
              f"wind+solar A {r['gen_mae_A_MW'] / 1000:.2f} GW vs TSO {r['gen_mae_TSO_MW'] / 1000:.2f} GW, epochs {r['epochs']}")


# ---------------------------------------------------------------------------------------------- figure: learning curves
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.9), sharey=True)
freq_name = {12: "yearly", 3: "3 months", 2: "2 months", 1: "monthly"}
for ax, y in zip(axs, YEARS):
    E = CUR[1][y]["epochs"]
    n = len(CUR[1][y]["val"])
    xs = np.arange(1, n + 1)
    ax.plot(xs, CUR[1][y]["train"], color=TEXT2, lw=1.2, ls=(0, (4, 2)))
    for col, m in zip(RAMP, (12, 3, 2, 1)):
        ax.plot(xs, CUR[m][y]["val"], color=col, lw=1.6)
    ax.axvline(E, color=AXIS, lw=0.8, ls=":")
    ax.set_title(f"Forecast year {y}", fontsize=9, color=TEXT, loc="left")
    ax.set_xlabel("Epoch")
    ax.set_xlim(1, n)
    ax.text(E + 0.5, 0.99, f"{E} epochs", transform=ax.get_xaxis_transform(), fontsize=7.5, color=TEXT2, va="top")
axs[0].set_ylabel("MAE / naive MAE")
ymax = max(max(CUR[m][y]["val"][3:]) for m in CUR for y in YEARS)
axs[0].set_ylim(0.3, min(1.2, ymax * 1.05))
h = [plt.Line2D([], [], color=RAMP[i], lw=1.8) for i in range(4)] + [plt.Line2D([], [], color=TEXT2, lw=1.2, ls=(0, (4, 2)))]
fig.legend(h, ["forecast, refit yearly", "every 3 months", "every 2 months", "every month", "training (every month)"],
           loc="lower center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(OUT / "learning_curves.pdf")
plt.close(fig)

# ---------------------------------------------------------------------------------------------- figure: error by month
xs = np.arange(len(by_m))
labels = [str(p) for p in by_m.index]
fig, axs = plt.subplots(3, 1, figsize=(7.4, 5.3), sharex=True, gridspec_kw={"height_ratios": [2.4, 1.2, 1.0], "hspace": 0.12})
ax = axs[0]
for k, col, lw in [("Naive", NAIVE, 1.2), ("LEAR", ORANGE, 1.4), ("Generic TCN", AQUA, 1.4), ("C", BLUE, 2.0)]:
    ax.plot(xs, by_m[k], color=col, lw=lw, marker="o", ms=3, label={"C": "Our model"}.get(k, k))
ax.set_ylabel("MAE (EUR/MWh)")
ax.legend(frameon=False, ncol=4, fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 1.0))
i15 = labels.index("2025-10")
for a in axs:
    a.axvline(i15 - 0.5, color=AXIS, lw=0.8, ls=":")
axs[0].text(i15 - 0.4, 0.97, "quarter-hourly\nauction", transform=axs[0].get_xaxis_transform(), fontsize=7.5, color=TEXT2, va="top")
axs[1].bar(xs, bias.to_numpy(), color=BLUE, width=0.7)
axs[1].axhline(0, color=AXIS, lw=0.8)
axs[1].set_ylabel("Our model's\nbias (EUR/MWh)")
axs[2].plot(xs, price_m.to_numpy(), color=TEXT2, lw=1.4, marker="o", ms=3)
axs[2].set_ylabel("Mean price\n(EUR/MWh)")
axs[2].set_xticks(xs[::2], labels[::2], rotation=45, ha="right")
fig.savefig(OUT / "error_by_month.pdf", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------------------------- figure: supply curves
sc = RUN / "supply_curves.json"
if sc.exists():
    S = json.load(open(sc))
    grid = np.array(S["grid"])
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.3))
    pal = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]
    print("== SUPPLY CURVES (hour 18, first test refit)")
    handles, names = [], []
    for col, (d, v) in zip(pal, S["curves"].items()):
        cv = np.array(v["curve"])
        for ax in axs:
            ax.plot(grid, cv, color=col, lw=1.8)
            ax.scatter([v["rl"]], [v["price"]], color=col, s=26, zorder=3, edgecolor="white", linewidth=0.8)
        handles.append(plt.Line2D([], [], color=col, lw=1.8))
        names.append(f"{d} (gas {v['gas']:.0f} EUR/MWh)")
        print(f"   {d}: TTF {v['gas']:.0f} EUR/MWh, residual load from A {v['rl']:.1f} GW, curve there "
              f"{np.interp(v['rl'], grid, cv):.0f}, actual {v['price']:.0f}; curve at 0/20/40/60 GW "
              f"{[round(float(np.interp(x, grid, cv))) for x in (0, 20, 40, 60)]}")
    axs[0].set_title("All days", fontsize=9, loc="left", color=TEXT)
    axs[1].set_title("Zoom: without 24 Aug 2022", fontsize=9, loc="left", color=TEXT)
    axs[1].set_ylim(-20, 320)
    for ax in axs:
        ax.set_xlim(-10, 80)
        ax.set_xlabel("Residual load (GW)")
    axs[0].set_ylabel("Price (EUR/MWh)")
    handles.append(plt.Line2D([], [], color=TEXT2, lw=0, marker="o", ms=5))
    names.append("residual load from Network A, actual price")
    fig.legend(handles, names, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(OUT / "supply_curves.pdf")
    plt.close(fig)
else:
    print("supply_curves.json missing: run supply_curves.py first")
