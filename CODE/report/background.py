"""Figure 2 and the numbers of Sections 1 and 2 of the report (and the 2022 gas-price check of Section 7), from
the per-source tables in DATA/interim and the model table in DATA/processed. Needs numpy, pandas, matplotlib.

    python CODE/report/background.py

Figure 2, two panels sharing the x-axis (residual load):
  (a) which plants cover the residual load: average output per 2 GW bin, by plant type, ordered by running
      cost; sample 16 Apr 2023 (after the nuclear exit) - 31 Oct 2026;
  (b) hourly day-ahead price, median per 2 GW bin, for four levels of the gas price; 1 Jan 2019 - 31 Oct 2026.
Writes RESULTS/figures/merit_order.pdf.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "DATA" / "interim"
OUT = ROOT / "RESULTS" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# colours (both ordinal ramps validated with the dataviz validator, --ordinal: all checks pass)
BLUES = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]               # gas price: light -> dark = cheap -> expensive
ORANGES = ["#f9a36f", "#f47230", "#cf5418", "#9e3c0e", "#672508"]   # plants: light -> dark = cheap -> expensive
TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e6e6e6", "#999999"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": AXIS, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.linewidth": 0.6, "pdf.fonttype": 42})

# plant types of panel (a), from the bottom of the merit order to the top
BANDS = [("Biomass, hydro", ["gen_biomass", "gen_hydro", "gen_other_renewable"]),
         ("Lignite", ["gen_lignite"]),
         ("Hard coal", ["gen_hard_coal"]),
         ("Gas", ["gen_gas"]),
         ("Storage, other", ["gen_pumped_storage", "gen_other_conventional"])]
GEN = ["gen_nuclear", "gen_lignite", "gen_hard_coal", "gen_gas", "gen_wind_offshore", "gen_wind_onshore", "gen_solar",
       "gen_biomass", "gen_hydro", "gen_pumped_storage", "gen_other_conventional", "gen_other_renewable"]

# ---- data: SMARD price, actual residual load and generation; TTF close of the same day (carried over weekends)
s = pd.read_csv(DATA / "smard_hourly.csv.gz", usecols=["timestamp_utc", "price_DE_LU", "residual_load_actual",
                "load_actual"] + GEN, parse_dates=["timestamp_utc"], index_col="timestamp_utc")
s.index = s.index.tz_convert("Europe/Berlin")
s = s[(s.index >= "2019-01-01") & (s.index < "2026-11-01")].dropna(subset=["price_DE_LU", "residual_load_actual"])
ttf = pd.read_csv(DATA / "ttf_daily.csv", parse_dates=["date"]).set_index("date")["close"].dropna().sort_index()
ttf_trading = ttf.copy()
ttf = ttf.reindex(pd.date_range(ttf.index.min(), "2026-11-01"), method="ffill")
s["gas"] = ttf.reindex(s.index.tz_localize(None).normalize()).to_numpy()
s["rl_gw"] = s["residual_load_actual"] / 1000

# ---- numbers quoted in the text
by_year = s.groupby(s.index.year)
print("corr(price, residual load):", by_year.apply(lambda g: g.price_DE_LU.corr(g.rl_gw)).round(2).to_dict())
print("slope EUR/MWh per GW:", by_year.apply(lambda g: np.polyfit(g.rl_gw, g.price_DE_LU, 1)[0]).round(1).to_dict())
print("negative-price hours per year:", (s.price_DE_LU < 0).groupby(s.index.year).sum().to_dict())
print("lowest price:", s.price_DE_LU.min(), "on", s.price_DE_LU.idxmin())
print("share of hours with residual load < 10 GW that had a negative price:",
      round((s.loc[s.rl_gw < 10, "price_DE_LU"] < 0).mean(), 2))
print("highest residual load in an hour with a negative price (GW):", round(s.loc[s.price_DE_LU < 0, "rl_gw"].max(), 1))
comp = s[["load_actual", "gen_wind_onshore", "gen_wind_offshore", "gen_solar"]].dropna()
gap = (s.loc[comp.index, "residual_load_actual"] - comp.load_actual + comp.gen_wind_onshore + comp.gen_wind_offshore
       + comp.gen_solar).abs()
print("SMARD residual load = load - wind - solar (share of hours within 1 MW):", round((gap < 1).mean(), 4))

# Section 2.1: share of installed capacity vs share of output, 2025 (Energy-Charts yearly capacity, SMARD output)
cap = pd.read_csv(DATA / "capacity_yearly.csv").set_index("year").loc[2025]
cap = cap[[c for c in cap.index if c.startswith("cap_de_") and c != "cap_de_solar_dc"]].astype(float).fillna(0)
out25 = s.loc[s.index.year == 2025, GEN].sum()
for name, c, g in [("solar", "cap_de_solar_ac", "gen_solar"), ("lignite", "cap_de_lignite", "gen_lignite"),
                   ("gas", "cap_de_gas", "gen_gas")]:
    print(f"2025 {name}: {100 * cap[c] / cap.sum():.0f} % of installed capacity, "
          f"{100 * out25[g] / out25.sum():.0f} % of output")

# Section 7: 2022 as a stress test (gas prices above anything before 2022)
pre = ttf_trading[:"2021-12-31"].max()
print(f"TTF max before 2022: {pre:.0f}; 2022 max: {ttf_trading['2022'].max():.0f}; share of 2022 trading days "
      f"above the earlier max: {(ttf_trading['2022'] > pre).mean():.2f}")


# Section 1: yearly mean price and share of the load forecast covered by wind and solar (model table)
d = pd.read_csv(ROOT / "DATA" / "processed" / "dataset_hourly.csv.gz", usecols=["day_D", "price_DE_LU", "load_forecast_mw",
                "gen_onshore_mw", "gen_offshore_mw", "gen_pv_mw"], parse_dates=["day_D"])
yr = d["day_D"].dt.year
print("mean price by year:", d["price_DE_LU"].groupby(yr).mean().round(1).to_dict())
ws = d[["gen_onshore_mw", "gen_offshore_mw", "gen_pv_mw"]].sum(axis=1, min_count=3)
ok = ws.notna() & d["load_forecast_mw"].notna()
print("wind + solar / load forecast by year:", (ws[ok].groupby(yr[ok]).sum() / d.loc[ok, "load_forecast_mw"].groupby(yr[ok]).sum()).round(2).to_dict())

# ---- Figure 2
edges = np.arange(-6, 70, 2.0)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.3, 6.0), sharex=True)

# panel (a): average output of each plant type per 2 GW bin of residual load, after the nuclear exit
p = s[s.index >= "2023-04-16"]
names = [n for n, _ in BANDS]
plants = pd.DataFrame({n: p[cols].sum(axis=1, min_count=len(cols)) for n, cols in BANDS}).div(1000)
plants["rl_gw"] = p["rl_gw"]
plants = plants.dropna()
grp = plants.groupby(pd.cut(plants.rl_gw, edges), observed=True)
avg = grp[names].mean()[grp.size() >= 100]                          # bins with at least 100 hours
xa = np.array([iv.mid for iv in avg.index])
ax1.axhline(0, color=AXIS, lw=0.6, zorder=1)
ax1.stackplot(xa, avg.T.to_numpy(), colors=ORANGES, labels=names, edgecolor="white", linewidth=0.8, zorder=2)
ax1.plot([-6, 66], [-6, 66], color=TEXT, lw=1.0, ls=(0, (4, 3)), zorder=3, label="Residual load")
# the gap between the plants' output (top of the bands) and the residual load (dashed line) is net trade
top = pd.Series(avg.sum(axis=1).to_numpy(), index=xa)
for xg, name, dx, ha, col, lw in [(1, "net exports", 0, "center", "white", 1.0),     # arrow over the bands
                                  (61, "net imports", 1.5, "left", TEXT2, 0.7)]:   # arrow over white space
    xg = xa[np.abs(xa - xg).argmin()]
    ax1.annotate("", xy=(xg, xg), xytext=(xg, top[xg]),
                 arrowprops=dict(arrowstyle="<->", color=col, lw=lw, shrinkA=0, shrinkB=0), zorder=4)
    ax1.text(xg + dx, (max(xg, top[xg]) + 3.5) if dx == 0 else (xg + top[xg]) / 2, name, fontsize=7.5,
             color=TEXT2, ha=ha, va="center")
handles, labels = ax1.get_legend_handles_labels()
order = list(range(len(names)))[::-1] + [len(names)]               # top band first, dashed line last
leg = ax1.legend([handles[i] for i in order], [labels[i] for i in order], title="Plant type (cheap at the bottom)",
                 loc="upper left", frameon=False, fontsize=7.5, title_fontsize=7.5)
leg.get_title().set_color(TEXT)
ax1.set_ylabel("Average output (GW)\nper 2 GW bin")
ax1.set_ylim(-7, 68)
ax1.set_title("(a) Which plants cover the residual load (16 April 2023 to October 2026)", loc="left",
              fontsize=8, color=TEXT)
total = avg.sum(axis=1)
cross = xa[np.argmax(total.to_numpy() < xa)]
lo, hi = avg.iloc[(np.abs(xa - 1)).argmin()], avg.iloc[(np.abs(xa - 61)).argmin()]
print(f"panel (a): {len(plants):,} hours; output at residual load ~1 GW vs ~61 GW: "
      + ", ".join(f"{n} {lo[n]:.1f} -> {hi[n]:.1f}" for n in names)
      + f"; total {lo.sum():.1f} -> {hi.sum():.1f}; plants produce less than the residual load from ~{cross:.0f} GW")

# panel (b): median price per 2 GW bin, by gas price
groups = [(0, 25, "below 25"), (25, 50, "25 to 50"), (50, 100, "50 to 100"), (100, np.inf, "100 and above")]
ends = []                                                           # line ends for the direct labels
ax2.axhline(0, color=AXIS, lw=0.6, zorder=1)
for (lo_, hi_, name), col in zip(groups, BLUES):
    g = s[(s.gas >= lo_) & (s.gas < hi_)]
    med = g.groupby(pd.cut(g.rl_gw, edges), observed=True)["price_DE_LU"].agg(["median", "size"])
    med = med[med["size"] >= 100]                                   # bins with at least 100 hours
    x = np.array([iv.mid for iv in med.index])
    ax2.plot(x, med["median"], color=col, lw=1.5, solid_capstyle="round", solid_joinstyle="round", zorder=3,
             label=f"{name} ({len(g):,} h)")
    ax2.plot(x[-1], med["median"].iloc[-1], "o", ms=4.5, color=col, mec="white", mew=1.0, zorder=4)
    ends.append((x[-1], med["median"].iloc[-1], name))
    print(f"gas {name}: {len(g):,} hours, median price at 20-30 GW: "
          f"{g.loc[(g.rl_gw >= 20) & (g.rl_gw < 30), 'price_DE_LU'].median():.0f}")
# direct labels at the line ends, pushed apart vertically so they never overlap
ends.sort(key=lambda e: e[1])
ys = []
for _, y, _ in ends:
    ys.append(max(y, ys[-1] + 24) if ys else y)
for (x, y, name), yl in zip(ends, ys):
    ax2.annotate(name, (x, y), xytext=(x + 1.2, yl), textcoords="data", va="center", fontsize=7.5, color=TEXT)
ax2.set_xlabel("Residual load (GW): demand minus wind and solar generation")
ax2.set_ylabel("Day-ahead price (EUR/MWh)\nmedian per 2 GW bin")
ax2.set_title("(b) Price by gas price level (January 2019 to October 2026)", loc="left", fontsize=8, color=TEXT)
leg = ax2.legend(title="Gas price (TTF, EUR/MWh)", loc="upper left", frameon=False, fontsize=7.5, title_fontsize=7.5)
leg.get_title().set_color(TEXT)

for ax in (ax1, ax2):
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
ax2.set_xlim(-6, 78)
fig.tight_layout(h_pad=1.5)
fig.savefig(OUT / "merit_order.pdf")
print("->", OUT / "merit_order.pdf")

