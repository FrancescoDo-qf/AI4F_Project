"""Data-quality checks over DATA/interim for the modelling sample (1 Oct 2018 .. 31 Oct 2026).

Counts and flags only: nothing is changed or filled. Printed and saved to DATA/interim/quality_report.txt.
Each check prints OK / WARN / MISSING so the report can be scanned quickly.

  1. coverage    every expected table exists and spans the sample; hourly grid complete, no duplicates
  2. missing     missing hours per column and year, longest missing run
  3. stuck       a value repeated >= 24 h in a row (frozen feed), zeros excluded where they are physical
  4. ranges      physical bounds (prices within the harmonised -500..4000 EUR/MWh limits, no negative
                 generation/load), capacity factors <= 1
  5. identities  SMARD residual load = load - wind - solar; exch_sum = sum of borders;
                 TSO forecasts are real forecasts (not copies of the actuals); SMARD vs ENTSO-E load forecast
  6. daily       TTF/EUA: NaN, gaps, jumps > 30 % (contract rolls flagged), zero-volume days
  7. low-freq    coal/capacity: last value vs sample end, year-on-year capacity jumps > 30 %
"""
import numpy as np
import pandas as pd

from .common import log
from .config import INTERIM, SAMPLE_END_UTC, SAMPLE_START_UTC

S0, S1 = SAMPLE_START_UTC, SAMPLE_END_UTC
OUT = []


def say(level, msg):
    line = f"[{level:<7}] {msg}"
    OUT.append(line)
    print(line, flush=True)


def section(title):
    OUT.append("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)
    print(OUT[-1], flush=True)


def _hourly(name):
    p = INTERIM / name
    if not p.exists():
        say("MISSING", f"{name} not found (run retrieve.py for its source)")
        return None
    d = pd.read_csv(p, parse_dates=["timestamp_utc"], index_col="timestamp_utc").sort_index()
    return d


def _runs(mask):
    """Lengths of consecutive True runs, with the start label of each run."""
    m = mask.astype(int)
    grp = (m.diff() != 0).cumsum()
    r = m.groupby(grp).agg(["sum", "size"])
    starts = mask.index.to_series().groupby(grp.values).first()
    r = r[r["sum"] > 0]
    return pd.Series(r["size"].values, index=pd.Index(starts.loc[r.index].tolist()))   # keeps the tz


# ---------------------------------------------------------------------------------------------
def check_hourly(name, d, nonneg=(), allow_zero_runs=()):
    grid = pd.date_range(S0, S1, freq="h", inclusive="left")
    d = d[(d.index >= S0) & (d.index < S1)]
    dup = d.index.duplicated().sum()
    gap = len(grid.difference(d.index))
    lvl = "OK" if dup == 0 and gap == 0 else "WARN"
    say(lvl, f"{name}: {len(d):,} hours {d.index.min():%Y-%m-%d %H}..{d.index.max():%Y-%m-%d %H} UTC; "
             f"grid hours absent {gap:,}, duplicates {dup}")
    d = d.reindex(grid)
    num = d.select_dtypes("number")
    yr = num.index.year
    for c in num:
        x = num[c]
        na = x.isna()
        if na.all():
            say("WARN", f"  {c}: empty in sample")
            continue
        if na.any():
            runs = _runs(na)
            by_year = {int(k): int(v) for k, v in na.groupby(yr).sum().items() if v}
            lvl = "WARN" if na.mean() > 0.01 or runs.max() >= 24 else "INFO"
            say(lvl, f"  {c}: missing {na.sum():,} h ({100 * na.mean():.2f} %), by year {by_year}, "
                     f"longest run {runs.max()} h from {pd.Timestamp(runs.idxmax()):%Y-%m-%d %H}")
        # frozen feed: same value >= 24 h (zeros allowed for solar at night, nuclear after Apr 2023, ...)
        same = x.diff().eq(0) & x.notna()
        if c in allow_zero_runs:
            same &= x.ne(0)
        if same.any():
            r = _runs(same)
            if r.max() >= 24:
                start = pd.Timestamp(r.idxmax())
                say("WARN", f"  {c}: value frozen for {r.max() + 1} h from {start:%Y-%m-%d %H} "
                            f"(= {x.loc[start]:.1f}); {int((r >= 24).sum())} such run(s)")
        if c in nonneg and (x < 0).any():
            neg = x[x < 0]
            say("WARN", f"  {c}: {len(neg)} negative hours, min {neg.min():.0f} "
                        f"(first {neg.index[0]:%Y-%m-%d %H})")
    return num


def check_smard(s):
    section("SMARD hourly (prices, load, TSO forecasts, generation)")
    gen = [c for c in s if c.startswith("gen_") and c != "gen_forecast_other"]
    s = check_hourly("smard_hourly", s,
                     nonneg=gen + ["load_actual", "load_forecast", "wind_onshore_forecast",
                                   "wind_offshore_forecast", "solar_forecast", "gen_forecast_other"],
                     allow_zero_runs=["gen_solar", "solar_forecast", "gen_nuclear", "gen_wind_offshore",
                                      "gen_pumped_storage"] + [c for c in s if c.startswith("price_")])
    say("INFO", "  nuclear exit: last hour > 0 = "
                f"{s.index[s.gen_nuclear.fillna(0) > 0].max():%Y-%m-%d %H} UTC (expected 2023-04-15)")
    # prices: harmonised SDAC limits -500 / +4000 EUR/MWh (cap raised to 4000 in 2022, 5000 later)
    for c in [c for c in s if c.startswith("price_")]:
        x = s[c]
        out = x[(x < -500) | (x > 5000)]
        floor = int((x <= -499.99).sum())
        say("OK" if out.empty else "WARN",
            f"  {c}: min {x.min():.1f} max {x.max():.1f}, negative {int((x < 0).sum()):,} h, "
            f"at floor -500: {floor} h, outside limits: {len(out)}")
    # identities
    rl = s.residual_load_actual - (s.load_actual - s.gen_wind_onshore - s.gen_wind_offshore - s.gen_solar)
    say("OK" if rl.abs().quantile(0.99) < 50 else "WARN",
        f"  residual_load = load - wind - solar: |diff| p99 {rl.abs().quantile(0.99):.0f} MW, max {rl.abs().max():.0f}")
    for f, a in [("wind_onshore_forecast", "gen_wind_onshore"), ("wind_offshore_forecast", "gen_wind_offshore"),
                 ("solar_forecast", "gen_solar"), ("load_forecast", "load_actual")]:
        e = (s[f] - s[a]).abs()
        rel = e.mean() / s[a].mean()
        say("OK" if 0.01 < rel < 0.5 else "WARN",
            f"  {f} vs {a}: MAE {e.mean():.0f} MW ({100 * rel:.1f} % of mean), "
            f"by year {e.groupby(e.index.year).mean().round(0).astype(int).to_dict()}")
    return s


def check_capacity_factors(s):
    cap = pd.read_csv(INTERIM / "capacity_monthly.csv", parse_dates=["month"]).set_index("month")
    m = s.index.tz_convert(None).to_period("M").to_timestamp()
    for g, c in [("gen_wind_onshore", "cap_wind_onshore"), ("gen_wind_offshore", "cap_wind_offshore"),
                 ("gen_solar", "cap_solar_ac")]:
        cf = pd.Series(s[g].values / 1000 / cap[c].reindex(m).values, index=s.index)
        say("OK" if cf.max() <= 1.0 else "WARN",
            f"  capacity factor {g}/{c}: max {cf.max():.2f} ({cf.idxmax():%Y-%m-%d %H}), "
            f"hours > 1: {int((cf > 1).sum())}, mean by year {cf.groupby(cf.index.year).mean().round(3).to_dict()}")
    daily_solar = s.gen_solar.resample("D").sum(min_count=20)
    zero = daily_solar[daily_solar == 0]
    say("OK" if zero.empty else "WARN", f"  days with zero solar: {len(zero)}")


def check_exchanges():
    section("energy-charts commercial exchanges (GW, + = import)")
    e = _hourly("exchanges_hourly.csv.gz")
    if e is None:
        return
    e = check_hourly("exchanges_hourly", e)
    parts = e.drop(columns="exch_sum")
    diff = (parts.sum(axis=1, min_count=1) - e.exch_sum).abs()
    say("OK" if diff.quantile(0.99) < 0.05 else "WARN",
        f"  exch_sum = sum of borders: |diff| p99 {diff.quantile(0.99):.3f} GW, max {diff.max():.3f} GW")
    for c in ["exch_belgium", "exch_norway"]:
        if c in e:
            say("INFO", f"  {c} first value {e[c].first_valid_index():%Y-%m-%d} (ALEGrO / NordLink "
                        "commissioning): NaN before is structural, treat as 0, not as missing data")


def check_entsoe():
    section("ENTSO-E day-ahead forecasts (DE-LU + neighbours), French nuclear, outages")
    f = _hourly("entsoe_forecasts_hourly.csv.gz")
    if f is not None:
        f = check_hourly("entsoe_forecasts_hourly", f, nonneg=[c for c in f if c.endswith("_load")],
                         allow_zero_runs=[c for c in f if "solar" in c or "offshore" in c])
        zones = sorted({c.split("_")[1] if not c.startswith("fc_DE_LU") else "DE_LU" for c in f})
        say("INFO", f"  zones present: {zones}")
        s = pd.read_csv(INTERIM / "smard_hourly.csv.gz", parse_dates=["timestamp_utc"],
                        index_col="timestamp_utc").reindex(f.index)
        if "fc_DE_LU_load" in f:
            both = s.load_forecast.notna() & f.fc_DE_LU_load.notna()
            d = (s.load_forecast - f.fc_DE_LU_load)[both]
            fill = int((s.load_forecast.isna() & f.fc_DE_LU_load.notna()).sum())
            say("INFO", f"  SMARD vs ENTSO-E DE-LU load forecast: median |diff| {d.abs().median():.0f} MW, "
                        f"corr {s.load_forecast[both].corr(f.fc_DE_LU_load[both]):.3f}; "
                        f"ENTSO-E can fill {fill:,} of {int(s.load_forecast.isna().sum()):,} SMARD-missing hours")
    n = _hourly("entsoe_fr_nuclear_hourly.csv.gz")
    if n is not None:
        n = check_hourly("entsoe_fr_nuclear_hourly", n, nonneg=list(n.columns))
        x = n.iloc[:, 0]
        say("OK" if 0 < x.min() and x.max() < 64000 else "WARN",
            f"  FR nuclear: {x.min():.0f}..{x.max():.0f} MW (installed ~61-63 GW), mean GW by year "
            f"{(x.groupby(x.index.year).mean() / 1000).round(1).to_dict()}")
    p = INTERIM / "entsoe_unavailability.csv.gz"
    if not p.exists():
        say("MISSING", "entsoe_unavailability.csv.gz not found")
    else:
        u = pd.read_csv(p, parse_dates=["published_utc", "start_utc", "end_utc"])
        for z, g in u.groupby("zone"):
            yrs = g.published_utc.dt.year.value_counts().sort_index().to_dict()
            say("OK" if len(yrs) >= 8 else "WARN", f"  outages {z}: {len(g):,} message periods, by publication year {yrs}")


def check_gfs():
    section("GFS weather (Google Earth Engine)")
    files = sorted(INTERIM.glob("gfs_dayD_*.csv.gz"))
    if not files:
        say("MISSING", "no gfs_dayD_*.csv.gz: run retrieve.py gfs (needs GEE_PROJECT + earthengine authenticate)")
        return
    g = pd.read_csv(files[-1], parse_dates=["valid_utc", "run_utc"], low_memory=False)
    g["day_D"] = pd.to_datetime(g.day_D)
    v = g.valid_utc
    say("INFO", f"{files[-1].name}: {len(g):,} rows, {v.min()}..{v.max()}, regions {g['region'].nunique()} "
                f"{sorted(g.region.unique())}")
    g = g[(v >= S0) & (v < S1)]
    exp = pd.date_range(S0, S1, freq="h", inclusive="left")
    dup = int(g.duplicated(["region", "valid_utc"]).sum())
    say("OK" if dup == 0 else "WARN", f"  duplicate (region, valid_utc) rows: {dup}")
    absent = {r: exp.difference(pd.DatetimeIndex(gr.valid_utc)) for r, gr in g.groupby("region")}
    n_abs = {r: len(a) for r, a in absent.items()}
    say("OK" if max(n_abs.values()) == 0 else "WARN",
        f"  hours absent per region (of {len(exp):,}): {sorted(set(n_abs.values()))}")
    a = next(iter(absent.values()))
    if len(a):
        days = pd.Series(a.tz_convert("Europe/Berlin").date).value_counts().sort_index()
        say("INFO", f"  absent hours fall on {len(days)} delivery days, e.g. "
                    f"{[f'{d} ({n} h)' for d, n in days.head(12).items()]}")
    # anti-leakage: every row must come from the 00 UTC run of D-1
    exp_run = (g.day_D - pd.Timedelta(days=1)).dt.tz_localize("UTC")
    bad_run = int((g.run_utc != exp_run).sum())
    say("OK" if bad_run == 0 else "WARN",
        f"  run = 00 UTC of D-1 for every row: violations {bad_run:,}; forecast steps "
        f"{g.forecast_hours.min()}..{g.forecast_hours.max()} h")
    lead_ok = ((g.valid_utc - g.run_utc) / pd.Timedelta(hours=1) == g.forecast_hours).all()
    say("OK" if lead_ok else "WARN", f"  valid_utc = run_utc + forecast_hours: {lead_ok}")
    bounds = {"temp_c": (-35, 45), "ws10": (0, 40), "ws10_cubed": (0, 64000), "radiation_wm2": (0, 1100),
              "cloud_pct": (0, 100), "precip_mm": (0, 60), "snow_mm": (0, 60), "snow_on_panels_mm": (0, 500)}
    for c in [c for c in g.columns if g[c].dtype.kind == "f"]:
        x = g[c]
        lo, hi = bounds.get(c, (-np.inf, np.inf))
        out = int(((x < lo) | (x > hi)).sum())
        na = int(x.isna().sum())
        say("OK" if out == 0 and na == 0 else "WARN",
            f"  {c:<18} NaN {na:,}  range {x.min():.2f}..{x.max():.2f}  outside [{lo}, {hi}]: {out}")
    # wind^3 consistency: the regional mean of ws^3 >= (mean ws)^3 (Jensen)
    jensen = int((g.ws10_cubed < g.ws10 ** 3 * 0.999).sum())
    say("OK" if jensen == 0 else "WARN", f"  ws10_cubed >= ws10^3 (cube of regional mean): violations {jensen:,}")
    night = g[g.hour_local.isin([0, 1, 2, 23])]
    say("OK" if night.radiation_wm2.max() < 25 else "WARN",
        f"  radiation at night (local 23-02 h): max {night.radiation_wm2.max():.1f} W/m2 "
        f"(< 25 = residue of de-averaging the 6-h GFS means, negligible)")
    # frozen data: a region whose daily temperature profile repeats the previous day exactly
    t = g.pivot_table(index="valid_utc", columns="region", values="temp_c")
    rep = int(((t - t.shift(24)).abs().sum(axis=1, min_count=1) == 0).sum())
    say("OK" if rep == 0 else "WARN", f"  hours identical to 24 h earlier in all regions (stale run copied): {rep}")
    # seasonal sanity, DE_land mean temperature by month and mean wind capacity proxy by year
    de = g[g.group == "DE_land"]
    say("INFO", f"  DE_land mean temp by month: "
                f"{de.groupby(de.valid_utc.dt.month).temp_c.mean().round(1).to_dict()}")
    say("INFO", f"  OFF_NORTHSEA mean ws10 by year: "
                f"{g[g.region == 'OFF_NORTHSEA'].groupby(g.valid_utc.dt.year).ws10.mean().round(2).to_dict()}")


def check_daily():
    section("Daily fuel and carbon prices (TTF, EUA, API2 reference)")
    t = pd.read_csv(INTERIM / "ttf_daily.csv", parse_dates=["date"]).set_index("date")
    t = t[(t.index >= "2018-09-01") & (t.index <= "2026-10-31")]
    r = np.log(t.close).diff()
    jumps = r[r.abs() > 0.3]
    say("INFO", f"TTF (Yahoo TTF=F): {len(t):,} days, NaN close {t.close.isna().sum()} "
                f"{t.index[t.close.isna()].strftime('%Y-%m-%d').tolist()}")
    # a real market move also shows up in the World Bank monthly EU gas price; a contract roll does not
    wb = pd.read_csv(INTERIM / "coal_monthly.csv", parse_dates=["month"]).set_index("month").gas_eu_usd_mmbtu
    wb_chg = np.log(wb).diff()
    for d, v in jumps.items():
        m = wb_chg.get(d.to_period("M").to_timestamp(), np.nan)
        ok = np.sign(m) == np.sign(v) and abs(m) > 0.15
        say("INFO" if ok else "WARN",
            f"  TTF jump {d:%Y-%m-%d} {100 * v:+.0f} %: World Bank month change {100 * m:+.0f} % -> "
            f"{'market move' if ok else 'not confirmed monthly: possible front-month ROLL or bad print'}")
    zv = t.zero_volume.groupby(t.index.year).sum()
    say("WARN" if zv.max() > 50 else "INFO",
        f"  zero-volume days (stale settlement, Yahoo): by year {zv.astype(int).to_dict()}")
    gaps = t.index.to_series().diff().dt.days
    say("OK" if gaps.max() <= 5 else "WARN", f"  longest calendar gap {int(gaps.max())} days")

    e = pd.read_csv(INTERIM / "eua_daily.csv", parse_dates=["date"]).set_index("date")
    e = e[(e.index >= "2018-09-01") & (e.index <= "2026-10-31")]
    g = e.index.to_series().diff().dt.days
    long = g[g > 10]
    say("INFO", f"EUA (EEX primary auctions): {len(e):,} auction days, {e.eua_eur_t.min():.2f}..{e.eua_eur_t.max():.2f} EUR/t")
    say("WARN" if long.size else "OK",
        f"  gaps > 10 days (no auctions; carry last value forward): "
        f"{[f'{d - pd.Timedelta(days=int(n)):%Y-%m-%d}+{int(n)}d' for d, n in long.items()]}")
    re = np.log(e.eua_eur_t).diff()
    say("OK" if (re.abs() > 0.3).sum() == 0 else "WARN", f"  auction-to-auction jumps > 30 %: {int((re.abs() > 0.3).sum())}")

    a = INTERIM / "api2_yahoo_daily.csv"
    if a.exists():
        a = pd.read_csv(a, parse_dates=["date"]).set_index("date")
        last = a.close.last_valid_index()
        say("WARN", f"API2 (Yahoo MTF=F): last valid close {last:%Y-%m-%d}; zero-volume share "
                    f"{100 * a.zero_volume.mean():.0f} %: reference only, use World Bank monthly coal")


def check_lowfreq():
    section("Monthly / yearly series (coal, installed capacity)")
    c = pd.read_csv(INTERIM / "coal_monthly.csv", parse_dates=["month"]).set_index("month")
    say("OK" if c.index.max() >= pd.Timestamp("2026-09-01") else "WARN",
        f"coal (World Bank): {c.index.min():%Y-%m}..{c.index.max():%Y-%m}, NaN {int(c.isna().sum().sum())} "
        f"(with a 1-month lag, Oct 2026 needs Sep 2026)")
    m = pd.read_csv(INTERIM / "capacity_monthly.csv", parse_dates=["month"]).set_index("month")
    say("OK" if m.index.max() >= pd.Timestamp("2026-09-01") else "WARN",
        f"capacity monthly (DE renewables): up to {m.index.max():%Y-%m}")
    p = INTERIM / "capacity_yearly.csv"
    if not p.exists():
        say("MISSING", "capacity_yearly.csv not found (retrieve.py capacity_yearly)")
        return
    y = pd.read_csv(p).set_index("year").drop(columns="date")
    y = y[(y.index >= 2017) & (y.index <= 2026)]
    for cc in sorted({col.split("_")[1] for col in y}):
        cols = [col for col in y if col.split("_")[1] == cc]
        last = y[cols].dropna(how="all").index.max()
        say("OK" if last >= 2025 else "WARN",
            f"capacity yearly {cc.upper()}: last year {last} (rule: use year Y-1 for delivery year Y)")
        for col in cols:
            # wind/solar fleets practically never shrink: a drop > 15 % is a reporting change in the source.
            # (Conventional closures and fast PV growth are real and not flagged.)
            if not any(k in col for k in ["wind", "solar"]):
                continue
            x = y[col].dropna()
            ch = x.pct_change()
            bad = ch[(ch < -0.15) & (x.shift() > 0.5)]
            if len(bad):
                say("WARN", f"  {col}: drop > 15 % (source revision? check before using): "
                            f"{[f'{i}: {x.shift()[i]:.1f}->{x[i]:.1f} GW' for i in bad.index]}")


def check_calendar():
    section("Calendar")
    k = pd.read_csv(INTERIM / "calendar_daily.csv", parse_dates=["day"])
    k = k[(k.day >= "2018-10-01") & (k.day <= "2026-10-31")]
    exp = pd.date_range("2018-10-01", "2026-10-31", freq="D")
    say("OK" if len(k) == len(exp) else "WARN", f"calendar: {len(k):,} days (expected {len(exp):,})")
    hol = k[k.holiday_national.astype(bool)].groupby(k.day.dt.year).size().to_dict()
    say("INFO", f"  national holidays per year {hol} (2018 and 2026 partial)")
    say("INFO", f"  hours_in_day {k.hours_in_day.value_counts().to_dict()}; "
                f"15-min regime from {k.loc[k.quarter_hour_regime.astype(bool), 'day'].min():%Y-%m-%d}")


def run():
    OUT.clear()
    section(f"DATA QUALITY REPORT  sample {S0:%Y-%m-%d %H} .. {S1:%Y-%m-%d %H} UTC (exclusive)")
    s = _hourly("smard_hourly.csv.gz")
    if s is not None:
        s = check_smard(s)
        check_capacity_factors(s)
    check_exchanges()
    check_entsoe()
    check_gfs()
    check_daily()
    check_lowfreq()
    check_calendar()
    n = {k: sum(line.startswith(f"[{k}") for line in OUT) for k in ["OK", "INFO", "WARN", "MISSING"]}
    section(f"SUMMARY  {n}")
    (INTERIM / "quality_report.txt").write_text("\n".join(OUT) + "\n")
    log("-> interim/quality_report.txt")
