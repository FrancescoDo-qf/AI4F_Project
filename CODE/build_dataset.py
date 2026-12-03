"""
build_dataset.py - AI4F project: from the tidy per-source tables (DATA/interim) to the model datasets.

    python CODE/build_dataset.py          # after python CODE/retrieve.py (and retrieve.py gfs)

Outputs in DATA/processed/
  block_a_targets.csv.gz   Block A labels: hourly actual generation and installed capacity (MW) for
                           onshore wind, offshore wind and PV. Format read by CODE/train_block_a.py
                           (TARGET_FILE); its GFS_FILE is DATA/interim/gfs_dayD_full_*.csv.gz.
  dataset_hourly.csv.gz    one row per delivery hour, delivery days 1 Oct 2018 .. 31 Oct 2026:
                           target price, every model input with its availability lag ALREADY applied,
                           Block A labels, benchmark/evaluation-only columns, and day-level flags
                           ok_A / ok_B (every input and label of that block present for all hours of the day)
  dataset_columns.csv      dictionary: column, group, source and availability rule of every column
  build_report.txt         what was built, corrected, filled and how many days each block keeps

Availability (auction closes 12:00 CET on D-1; config.AVAILABILITY):
  day D values      GFS (00 UTC run of D-1), TSO load forecast, neighbours' load forecasts, calendar
  last value <= D-2 TTF close, EUA auction price, French nuclear (mean over local day D-2), lagged
                    generation/exchanges
  previous month    German renewable capacity (monthly); coal: month m is usable from the 5th of m+1
  previous year     installed capacity by type (yearly, DE conventional and neighbours)
  D-1, D-2, ...     lagged prices (same local hour), for benchmarks and the "pure forecasting" variant only

Nothing is filled except where stated in the report (load forecast from ENTSO-E, same TSO data;
structural zeros). Days with gaps stay in the table with ok_A / ok_B = False: the models drop them.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)   # column-by-column build, ~170 columns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retrieval.config import INTERIM, ROOT   # noqa: E402

PROCESSED = ROOT / "DATA" / "processed"
TZ = "Europe/Berlin"
FIRST_DAY, LAST_DAY = "2018-10-01", "2026-10-31"          # delivery days (local), inclusive

DE_REGIONS = ["DE_CE", "DE_CW", "DE_NE", "DE_NW", "DE_SE", "DE_SW", "OFF_BALTIC", "OFF_NORTHSEA"]
GFS_VARS = ["temp_c", "u10", "v10", "ws10", "ws10_cubed", "radiation_wm2", "cloud_pct",
            "precip_mm", "snow_mm", "snow_on_panels_mm"]        # radiation_raw is not hour-aligned: left out
NEIGHBOURS = {"AT": ["AT"], "BE": ["BE"], "CZ": ["CZ"], "DK": ["DK_1", "DK_2"], "FR": ["FR"],
              "NL": ["NL"], "PL": ["PL"]}                       # country -> ENTSO-E zones
DE_CONVENTIONAL = ["nuclear", "lignite", "hard_coal", "gas", "oil", "hydro", "hydro_pumped_storage"]
FOREIGN_PRICES = ["BE", "DK1", "DK2", "FR", "NL", "AT", "PL_258", "CZ", "CH", "NO2"]

COLUMNS = []          # dictionary rows: (column, group, source, rule)
REPORT = []


def note(msg):
    REPORT.append(msg)
    print(msg, flush=True)


def doc(cols, group, source, rule):
    for c in ([cols] if isinstance(cols, str) else cols):
        COLUMNS.append({"column": c, "group": group, "source": source, "rule": rule})


def read_hourly(name):
    return pd.read_csv(INTERIM / name, parse_dates=["timestamp_utc"], index_col="timestamp_utc")


# ---------------------------------------------------------------------------------------------
# grid and helpers
# ---------------------------------------------------------------------------------------------
def make_grid():
    local = pd.date_range(FIRST_DAY, pd.Timestamp(LAST_DAY) + pd.Timedelta(days=1), freq="h",
                          tz=TZ, inclusive="left")
    g = pd.DataFrame(index=local.tz_convert("UTC"))
    g.index.name = "timestamp_utc"
    g["day_D"] = local.tz_localize(None).normalize()
    g["hour_local"] = local.hour
    g["hour_index"] = g.groupby("day_D").cumcount()          # 0..22/23/24: position within the day
    g["hours_in_day"] = g.groupby("day_D")["hour_local"].transform("size")
    g["day_of_year"] = local.dayofyear
    doc(["day_D", "hour_local", "hour_index", "hours_in_day", "day_of_year"], "meta", "derived",
        "deterministic (local German time)")
    return g


def lag_same_hour(grid, values, k):
    """Value of the same local hour on day D-k (first occurrence of a repeated DST hour)."""
    src = pd.DataFrame({"day_D": grid["day_D"], "hour_local": grid["hour_local"], "v": values.values})
    src = src.drop_duplicates(["day_D", "hour_local"])
    src["day_D"] = src["day_D"] + pd.Timedelta(days=k)
    out = grid[["day_D", "hour_local"]].merge(src, on=["day_D", "hour_local"], how="left")
    return out["v"].to_numpy()


def asof_daily(grid, daily, value_cols, lag_days):
    """Per delivery day D: last row of `daily` (index = date) dated <= D - lag_days."""
    days = pd.DataFrame({"day_D": grid["day_D"].unique()})
    days["cutoff"] = days["day_D"] - pd.Timedelta(days=lag_days)
    d = daily[value_cols].dropna(how="all").sort_index()
    d = d.assign(src_date=d.index).reset_index(drop=True)
    m = pd.merge_asof(days.sort_values("cutoff"), d.sort_values("src_date"),
                      left_on="cutoff", right_on="src_date", direction="backward")
    return grid[["day_D"]].merge(m.drop(columns="cutoff"), on="day_D", how="left").set_index(grid.index)


def per_day_all(grid, cols):
    """True for every hour of a day on which all `cols` are present in all hours."""
    ok = grid[cols].notna().all(axis=1)
    return ok.groupby(grid["day_D"]).transform("all")


# ---------------------------------------------------------------------------------------------
# blocks of columns
# ---------------------------------------------------------------------------------------------
def add_target_and_labels(g, smard):
    s = smard.reindex(g.index)
    g["price_DE_LU"] = s["price_DE_LU"]
    doc("price_DE_LU", "target", "SMARD 4169", "TARGET: day-ahead price of hour h of D, EUR/MWh")
    for new, old in [("gen_onshore_mw", "gen_wind_onshore"), ("gen_offshore_mw", "gen_wind_offshore"),
                     ("gen_pv_mw", "gen_solar")]:
        g[new] = s[old]
        doc(new, "label_A", f"SMARD {old}", "Block A LABEL (actual generation of D): never an input")
    for new, old in [("eval_load_actual_mw", "load_actual"), ("eval_residual_load_actual_mw", "residual_load_actual")]:
        g[new] = s[old]
        doc(new, "evaluation", f"SMARD {old}", "actual of D: evaluation only, never an input")
    for new, old in [("bench_tso_onshore_mw", "wind_onshore_forecast"),
                     ("bench_tso_offshore_mw", "wind_offshore_forecast"), ("bench_tso_pv_mw", "solar_forecast")]:
        g[new] = s[old]
        doc(new, "benchmark", f"SMARD {old}",
            "TSO day-ahead forecast of D: legal deadline after the auction -> comparison variant only")


def add_load_forecast(g, smard):
    s = smard["load_forecast"].reindex(g.index)
    e = read_hourly("entsoe_forecasts_hourly.csv.gz")["fc_DE_LU_load"].reindex(g.index)
    both = s.notna() & e.notna()
    diff = (s - e)[both].abs()
    fill = s.isna() & e.notna()
    g["load_forecast_mw"] = s.fillna(e)
    g["load_forecast_filled"] = fill
    doc("load_forecast_mw", "input_AB", "SMARD 411, gaps from ENTSO-E 6.1.B DE-LU",
        "day D (published before the auction); residual load = this - predicted wind - predicted PV")
    doc("load_forecast_filled", "flag", "derived", "True where the ENTSO-E value was used")
    note(f"load forecast: SMARD and ENTSO-E are the same TSO data (median |diff| {diff.median():.0f} MW, "
         f"p99 {diff.quantile(0.99):.0f} MW on {both.sum():,} common hours); "
         f"{fill.sum()} SMARD gaps filled from ENTSO-E, {g['load_forecast_mw'].isna().sum()} hours still missing "
         f"({g.loc[g['load_forecast_mw'].isna(), 'day_D'].nunique()} days, mostly Oct-Dec 2018)")


def add_gfs(g):
    files = sorted(INTERIM.glob("gfs_dayD_full_*.csv.gz")) or sorted(INTERIM.glob("gfs_dayD_*.csv.gz"))
    if not files:
        sys.exit("No GFS file in DATA/interim: run python CODE/retrieve.py gfs")
    gfs = pd.read_csv(files[-1], parse_dates=["valid_utc", "run_utc"], low_memory=False)
    gfs["day_D"] = pd.to_datetime(gfs["day_D"])
    bad = gfs["run_utc"] != (gfs["day_D"] - pd.Timedelta(days=1)).dt.tz_localize("UTC")
    if bad.any():
        sys.exit(f"GFS: {bad.sum()} rows not from the 00 UTC run of D-1: leakage, stop")
    note(f"GFS: {files[-1].name}, every row from the 00 UTC run of D-1 (checked)")
    wide = gfs.pivot_table(index="valid_utc", columns="region", values=GFS_VARS)
    wide.columns = [f"{v}_{r}" for v, r in wide.columns]
    wide = wide.reindex(g.index)
    de_cols = [f"{v}_{r}" for r in DE_REGIONS for v in GFS_VARS]
    for c in de_cols:
        g[c] = wide[c]
    doc(de_cols, "input_A", "GFS 0.25 deg via Earth Engine (gfs.py)", "00 UTC run of D-1, hour h of D")
    return wide


def add_capacity_de(g):
    m = pd.read_csv(INTERIM / "capacity_monthly.csv", parse_dates=["month"]).set_index("month")
    month = g["day_D"].dt.to_period("M").dt.to_timestamp() - pd.offsets.MonthBegin(1)   # previous month
    for new, old in [("cap_onshore_mw", "cap_wind_onshore"), ("cap_offshore_mw", "cap_wind_offshore"),
                     ("cap_pv_mw", "cap_solar_ac")]:
        g[new] = m[old].reindex(month).to_numpy() * 1000
        doc(new, "input_A", f"energy-charts monthly {old}", "previous month, MW (also the label denominator)")


def yearly_capacity():
    y = pd.read_csv(INTERIM / "capacity_yearly.csv").set_index("year").drop(columns="date")
    # Wind/solar fleets do not shrink: drops in the source are reporting artefacts (DK onshore 4.9 -> 3.0 GW
    # and DK solar in 2024, confirmed identical in ENTSO-E 14.1.A). Hold the highest value reached so far.
    ren = [c for c in y if any(k in c for k in ["wind", "solar"])]
    fixed = y[ren].cummax()
    changed = (fixed.round(3) != y[ren].round(3)) & y[ren].notna()
    for c in changed.columns[changed.any()]:
        yrs = changed.index[changed[c]].tolist()
        note(f"capacity correction {c}: years {yrs} {y.loc[yrs, c].round(2).tolist()} -> "
             f"{fixed.loc[yrs, c].round(2).tolist()} GW (running maximum)")
    y[ren] = fixed
    return y


def add_capacity_yearly(g, y):
    prev = g["day_D"].dt.year - 1
    for t in DE_CONVENTIONAL:
        c = f"cap_de_{t}"
        g[f"{c}_gw"] = y[c].reindex(prev).to_numpy()
        doc(f"{c}_gw", "input_B", "energy-charts yearly (DE)", "previous calendar year, GW")


def add_fuels(g):
    ttf = pd.read_csv(INTERIM / "ttf_daily.csv", parse_dates=["date"]).set_index("date")[["close"]]
    t = asof_daily(g, ttf.rename(columns={"close": "ttf_eur_mwh"}), ["ttf_eur_mwh"], 2)
    g["ttf_eur_mwh"], g["ttf_date"] = t["ttf_eur_mwh"], t["src_date"]
    g["ttf_age_days"] = (g["day_D"] - g["ttf_date"]).dt.days
    doc("ttf_eur_mwh", "input_B", "Yahoo TTF=F close", "last settlement dated <= D-2 (NaN closes skipped)")
    doc(["ttf_date", "ttf_age_days"], "trace", "derived", "date of the TTF value used, days before D")

    eua = pd.read_csv(INTERIM / "eua_daily.csv", parse_dates=["date"]).set_index("date")[["eua_eur_t"]]
    e = asof_daily(g, eua, ["eua_eur_t"], 2)
    g["eua_eur_t"], g["eua_date"] = e["eua_eur_t"], e["src_date"]
    g["eua_age_days"] = (g["day_D"] - g["eua_date"]).dt.days
    doc("eua_eur_t", "input_B", "EEX EUA primary auctions", "last auction dated <= D-2 (carried over year-end pauses)")
    doc(["eua_date", "eua_age_days"], "trace", "derived", "date of the EUA value used, days before D")

    coal = pd.read_csv(INTERIM / "coal_monthly.csv", parse_dates=["month"]).set_index("month")
    # month m is published early in m+1: usable from the 5th of m+1, decision taken on D-1
    usable = ((g["day_D"] - pd.Timedelta(days=1 + 4)).dt.to_period("M") - 1).dt.to_timestamp()
    for c in ["coal_aus_usd_t", "coal_saf_usd_t"]:
        g[c] = coal[c].reindex(usable).to_numpy()
        doc(c, "input_B", "World Bank Pink Sheet (monthly)", "month m usable from the 5th of m+1 (decision on D-1)")
    g["coal_month"] = usable.to_numpy()
    doc("coal_month", "trace", "derived", "month of the coal value used")


def add_fr_nuclear(g):
    n = read_hourly("entsoe_fr_nuclear_hourly.csv.gz").iloc[:, 0]
    day = n.index.tz_convert(TZ).tz_localize(None).normalize()
    daily = n.groupby(day).agg(["mean", "count"])
    daily = daily["mean"].where(daily["count"] >= 20)          # >= 20 of 23-25 hours, else missing
    g["fr_nuclear_d2_mw"] = daily.reindex(g["day_D"] - pd.Timedelta(days=2)).to_numpy()
    doc("fr_nuclear_d2_mw", "input_B", "ENTSO-E 16.1.B/C FR nuclear", "mean over local day D-2 (>= 20 hours)")


def add_foreign(g, wide, y):
    ent = read_hourly("entsoe_forecasts_hourly.csv.gz").reindex(g.index)
    prev = g["day_D"].dt.year - 1
    for cc, zones in NEIGHBOURS.items():
        k = cc.lower()
        wind = sum(y.get(f"cap_{k}_{t}", pd.Series(0.0, index=y.index)).fillna(0)
                   for t in ["wind_onshore", "wind_offshore"])
        pv = y[f"cap_{k}_solar_ac"]
        wind_gw, pv_gw = wind.reindex(prev).to_numpy(), pv.reindex(prev).to_numpy()
        g[f"wind_idx_{cc}"] = wind_gw * wide[f"ws10_cubed_NB_{cc}"]
        g[f"pv_idx_{cc}"] = pv_gw * wide[f"radiation_wm2_NB_{cc}"]
        g[f"temp_{cc}"] = wide[f"temp_c_NB_{cc}"]
        doc(f"wind_idx_{cc}", "input_B_foreign", "capacity_yearly x GFS",
            "wind capacity (on+offshore, previous year, GW) x ws10_cubed of D: an indicator, not MW")
        doc(f"pv_idx_{cc}", "input_B_foreign", "capacity_yearly x GFS",
            "PV capacity (previous year, GW) x radiation of D: an indicator, not MW")
        doc(f"temp_{cc}", "input_B_foreign", "GFS", "temperature of hour h of D")
        cols = [f"fc_{z}_load" for z in zones]
        g[f"load_fc_{cc}_mw"] = ent[cols].sum(axis=1, min_count=len(cols)) if all(c in ent for c in cols) else np.nan
        doc(f"load_fc_{cc}_mw", "optional_B", "ENTSO-E 6.1.B", "neighbour's day-ahead load forecast of D (optional input)")


def add_lags(g, smard):
    s = smard.reindex(g.index)
    for k in [1, 2, 3, 7]:
        g[f"price_DE_LU_lag{k}"] = lag_same_hour(g, s["price_DE_LU"], k)
        doc(f"price_DE_LU_lag{k}", "benchmark", "SMARD", f"price of the same local hour on D-{k} (benchmarks only)")
    for p in FOREIGN_PRICES:
        g[f"price_{p}_lag1"] = lag_same_hour(g, s[f"price_{p}"], 1)
        doc(f"price_{p}_lag1", "benchmark", "SMARD", "same local hour on D-1 (benchmarks only)")
    ex = read_hourly("exchanges_hourly.csv.gz").reindex(g.index)
    for c, src in [("gen_lignite", s), ("gen_hard_coal", s), ("gen_gas", s), ("exch_sum", ex)]:
        g[f"{c}_lag2"] = lag_same_hour(g, src[c], 2)
        doc(f"{c}_lag2", "optional_B", "SMARD / energy-charts", "same local hour on D-2 (optional lagged feature)")


def add_calendar(g):
    k = pd.read_csv(INTERIM / "calendar_daily.csv", parse_dates=["day"]).set_index("day")
    cols = ["weekday", "is_weekend", "holiday_national", "holiday_share_pop", "bridge_day",
            "christmas_period", "quarter_hour_regime"]
    for c in cols:
        g[c] = k[c].reindex(g["day_D"]).to_numpy()
    doc(cols, "input_AB", "calendar_features.py", "deterministic, day D")


# ---------------------------------------------------------------------------------------------
def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    g = make_grid()
    note(f"grid: {len(g):,} hours, {g['day_D'].nunique():,} delivery days {FIRST_DAY} .. {LAST_DAY}")
    smard = read_hourly("smard_hourly.csv.gz")
    add_target_and_labels(g, smard)
    add_load_forecast(g, smard)
    wide = add_gfs(g)
    add_capacity_de(g)
    y = yearly_capacity()
    add_capacity_yearly(g, y)
    add_fuels(g)
    add_fr_nuclear(g)
    add_foreign(g, wide, y)
    add_calendar(g)
    add_lags(g, smard)

    # --- anti-leakage assertions on the as-of columns
    assert (g["ttf_date"] <= g["day_D"] - pd.Timedelta(days=2)).all(), "TTF later than D-2"
    assert (g["eua_date"] <= g["day_D"] - pd.Timedelta(days=2)).all(), "EUA later than D-2"
    assert (g["coal_month"] + pd.offsets.MonthBegin(1) + pd.Timedelta(days=4)
            <= g["day_D"] - pd.Timedelta(days=1)).all(), "coal month not yet published on D-1"
    note("anti-leakage assertions passed (TTF/EUA <= D-2, coal published by D-1, GFS run of D-1)")

    # --- day-level completeness per block
    cols = pd.DataFrame(COLUMNS)
    a_in = cols.loc[cols.group.isin(["input_A"]), "column"].tolist()
    a_lab = cols.loc[cols.group == "label_A", "column"].tolist()
    b_in = cols.loc[cols.group.isin(["input_B", "input_B_foreign", "input_AB"]), "column"].tolist()
    g["ok_A"] = per_day_all(g, a_in + a_lab)
    g["ok_B"] = per_day_all(g, a_in + b_in + ["price_DE_LU"])
    doc("ok_A", "flag", "derived", "day has every Block A input and label in all hours")
    doc("ok_B", "flag", "derived", "day has every Block A + B input, load forecast and the target in all hours")

    days = g.groupby("day_D")[["ok_A", "ok_B"]].first()
    by_year = days.groupby(days.index.year).agg(days=("ok_A", "size"), ok_A=("ok_A", "sum"), ok_B=("ok_B", "sum"))
    note("\ndays kept per block (complete days):\n" + by_year.to_string())
    for blk, cl in [("A", a_in + a_lab), ("B", a_in + b_in + ["price_DE_LU"])]:
        bad = g.loc[~g[f"ok_{blk}"], cl]
        why = bad.isna().groupby(g.loc[bad.index, "day_D"]).any().sum()
        why = why[why > 0].sort_values(ascending=False)
        grp = why.groupby(why.index.str.replace(r"_(DE|OFF|NB)_[A-Z]+$", "_<region>", regex=True)).max()
        note(f"block {blk}: {(~days[f'ok_{blk}']).sum()} days dropped; days missing per input: "
             f"{grp.sort_values(ascending=False).astype(int).to_dict()}")
    cf = g[["gen_onshore_mw", "gen_offshore_mw", "gen_pv_mw"]].to_numpy() / \
        g[["cap_onshore_mw", "cap_offshore_mw", "cap_pv_mw"]].to_numpy()
    note(f"capacity factors (label / previous-month capacity): max {np.nanmax(cf, axis=0).round(3).tolist()}, "
         f"> 1: {int((cf > 1).sum())}")

    # --- outputs
    out = g.reset_index()
    out.to_csv(PROCESSED / "dataset_hourly.csv.gz", index=False, compression="gzip")
    a = out[["timestamp_utc", "gen_onshore_mw", "gen_offshore_mw", "gen_pv_mw",
             "cap_onshore_mw", "cap_offshore_mw", "cap_pv_mw"]].rename(columns={"timestamp_utc": "valid_utc"})
    a.to_csv(PROCESSED / "block_a_targets.csv.gz", index=False, compression="gzip")
    pd.DataFrame(COLUMNS).to_csv(PROCESSED / "dataset_columns.csv", index=False)
    note(f"\n-> processed/dataset_hourly.csv.gz: {len(out):,} rows x {out.shape[1]} columns")
    note(f"-> processed/block_a_targets.csv.gz: {len(a):,} rows (train_block_a.py TARGET_FILE)")
    note("-> processed/dataset_columns.csv: column dictionary")
    (PROCESSED / "build_report.txt").write_text("\n".join(REPORT) + "\n")


if __name__ == "__main__":
    main()
