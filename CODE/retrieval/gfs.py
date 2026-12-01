"""
gfs.py  -  AI4F project (DE-LU day-ahead prices): GFS weather forecasts from Google Earth Engine

ONE script: downloads the FULL historical GFS weather-forecast sample from Google Earth Engine
(every day, Oct 2018 -> Nov 2026), checks the RAW data, builds the clean dataset and prints
a data-quality analysis. Raw blocks go to DATA/raw/gfs/cache, the clean table to DATA/interim.

    python CODE/retrieve.py gfs                  # download (resumes if interrupted) + check + build
    python CODE/retrieve.py gfs --no-download    # only check + build from the local cache

GEE_PROJECT comes from the repo's .env (your Earth Engine project ID, not the display name).

What is extracted
  - Run: 00 UTC of day D-1 (available before the 12:00 CET auction).
  - Forecast steps 19..48 h = all 24 local hours of delivery day D.
  - Hourly regional means for 15 regions: 6 German land zones, 2 offshore areas (North Sea,
    Baltic), 7 neighbouring countries (DK, NL, BE, FR, PL, CZ, AT).
  - Variables: 2 m temperature, 10 m wind (u, v, speed, speed^3), downward shortwave
    radiation, total cloud cover, precipitation. Derived: snowfall and a snow-on-panels index.
  - GFS delivers radiation as 6-hour running averages and precipitation as 6-hour
    accumulations: both are converted to hourly values in the clean dataset.
  - Each row is the PRICE hour [valid_utc, valid_utc + 1 h): temperature/wind/cloud are the
    instantaneous values at valid_utc; radiation_wm2, precip_mm (and snow) are the totals over
    that hour (GFS step f+1). Join on valid_utc: hour_local repeats on the October DST day.

Missing values are NEVER filled. Output section 0 checks the RAW download (counting only,
before any processing); section 0b counts every change made by the cleaning step;
the later sections describe the clean dataset.

Output
  DATA/raw/gfs/cache/                      raw downloaded blocks (re-running resumes from here)
  DATA/interim/gfs_dayD_<period>.csv.gz    clean dataset: 1 row = delivery day D x local hour x region
  DATA/raw/gfs/run_output.txt              everything printed on screen

Requirements: pip install earthengine-api pandas numpy, and a Google Cloud project registered
for Earth Engine (free, noncommercial): https://code.earthengine.google.com/register

All code was drafted with an AI assistant and tested on synthetic data with injected errors;
review it before using it in the final project.
"""

import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

# =============================================================================
# CONFIGURATION
# =============================================================================
from .config import GEE_PROJECT, INTERIM, RAW   # GEE_PROJECT is read from .env

MODE = "full"                 # "full" (everything), "half" (PART 0 or 1) or "range"
PART = 0                      # (half) 0 = first half, 1 = second half
FROM_DATE = "2018-09-30"      # first run (day D-1); DE-LU prices start on 1 Oct 2018
TO_DATE = "2026-11-27"        # last run (day D-1); keep fixed so both halves match
BLOCK_WEEKS = 2               # (half) length of each block in weeks

START = "2024-01-01"          # (range) first run
END = "2024-12-31"            # (range) last run

N_WORKERS = 3                 # parallel requests (more -> "Too many concurrent aggregations")
MAX_RETRIES = 4
RAD_FLOOR_WM2 = 5.0           # radiation below this = 0 (numerical noise of the de-averaging)

# Snow proxy (precipitation + temperature)
SNOW_TEMP_C = 1.0             # precipitation at or below this temperature is treated as snow
MELT_MM_PER_DEGH = 0.15       # mm melted per degree above 0 C per hour (panels shed snow fast)
MELT_MM_PER_100WM2 = 0.10     # mm melted per 100 W/m2 of sunshine per hour
SNOW_RESET_ON_GAPS = False    # False = same values as the first (half-sample) run: snow keeps
                              # accumulating across the gaps between sampled blocks.
                              # True = accumulation restarts after any gap > 25 h (more realistic
                              # for a gapped sample; irrelevant on the full, continuous dataset).

RUN_HOUR_UTC = 0
STEP_MIN, STEP_MAX = 19, 48   # covers day D (steps 22..47) + the 6-h windows for de-averaging
SCALE = 27830                 # native GFS resolution (m)

OUT_DIR = RAW / "gfs"
CACHE_DIR = OUT_DIR / "cache"

BANDS = [
    "temperature_2m_above_ground",
    "u_component_of_wind_10m_above_ground",
    "v_component_of_wind_10m_above_ground",
    "downward_shortwave_radiation_flux",
    "total_cloud_cover_entire_atmosphere",
    "total_precipitation_surface",
]
RAD = "downward_shortwave_radiation_flux"
PRECIP = "total_precipitation_surface"

# Boxes [lon_min, lat_min, lon_max, lat_max]; German land zones are clipped to the border
DE_LAND_BOXES = {
    "DE_NW": [5.9, 52.5, 10.5, 55.1],   # Lower Saxony (north), Schleswig-Holstein
    "DE_NE": [10.5, 52.5, 15.1, 55.1],  # Mecklenburg-Vorpommern, Brandenburg (north)
    "DE_CW": [5.9, 50.3, 10.5, 52.5],   # North Rhine-Westphalia, Hesse
    "DE_CE": [10.5, 50.3, 15.1, 52.5],  # Saxony-Anhalt, Thuringia, Saxony
    "DE_SW": [5.9, 47.2, 10.0, 50.3],   # Baden-Wuerttemberg, Rhineland-Palatinate
    "DE_SE": [10.0, 47.2, 13.9, 50.3],  # Bavaria
}
OFFSHORE_BOXES = {"OFF_NORTHSEA": [5.5, 53.6, 8.3, 55.0], "OFF_BALTIC": [12.0, 54.3, 14.6, 55.1]}
NEIGHBOR_BOXES = {
    "NB_DK": [8.0, 54.6, 12.7, 57.8], "NB_NL": [3.4, 50.8, 7.2, 53.5],
    "NB_BE": [2.5, 49.5, 6.4, 51.5], "NB_FR": [-4.8, 42.3, 8.2, 51.1],
    "NB_PL": [14.1, 49.0, 24.2, 54.9], "NB_CZ": [12.1, 48.5, 18.9, 51.1],
    "NB_AT": [9.5, 46.4, 17.2, 49.0],
}
REGION_ORDER = list(DE_LAND_BOXES) + list(OFFSHORE_BOXES) + list(NEIGHBOR_BOXES)

SEASONS = ["Winter", "Spring", "Summer", "Autumn"]
SEASON_OF_MONTH = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
                   6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}
VALUE_COLS = ["temp_c", "u10", "v10", "ws10", "ws10_cubed", "radiation_wm2", "radiation_raw",
              "cloud_pct", "precip_mm", "snow_mm", "snow_on_panels_mm"]


# =============================================================================
# SAMPLING PLAN
# =============================================================================
def to_ms(dt):
    return int(dt.replace(tzinfo=timezone.utc).timestamp() * 1000)


def date_bounds():
    lo = datetime.strptime(FROM_DATE, "%Y-%m-%d")
    hi = (datetime.strptime(TO_DATE, "%Y-%m-%d") if TO_DATE
          else datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=1))
    return lo, hi.replace(hour=0, minute=0, second=0, microsecond=0)


def week_grid():
    """Fixed grid of 7-day blocks starting at FROM_DATE (identical for every person/run)."""
    lo, hi = date_bounds()
    weeks, d = [], lo
    while d <= hi:
        weeks.append([(d + timedelta(days=i)).replace(hour=RUN_HOUR_UTC) for i in range(7)
                      if d + timedelta(days=i) <= hi])
        d += timedelta(days=7)
    return weeks, lo, hi


def plan_chunks():
    """Returns (list of run datetimes, list of download blocks, sample tag)."""
    if MODE == "range":
        d0 = datetime.strptime(START, "%Y-%m-%d").replace(hour=RUN_HOUR_UTC)
        d1 = datetime.strptime(END, "%Y-%m-%d").replace(hour=RUN_HOUR_UTC)
        runs = [d0 + timedelta(days=i) for i in range((d1 - d0).days + 1)]
        chunks = [runs[i:i + 7] for i in range(0, len(runs), 7)]
        return runs, chunks, f"{START}_{END}"
    weeks, lo, hi = week_grid()
    span = f"{lo:%Y%m%d}-{hi:%Y%m%d}"
    if MODE == "full":
        chunks, tag = weeks, f"full_{span}"
    elif MODE == "half":
        if PART not in (0, 1):
            sys.exit("PART must be 0 or 1")
        chunks = [w for k, w in enumerate(weeks) if (k // BLOCK_WEEKS) % 2 == PART]
        tag = f"frac1of2_{span}" if PART == 0 else f"frac1of2_part1_{span}"
    else:
        sys.exit(f"Unknown MODE: {MODE}")
    return [d for c in chunks for d in c], chunks, tag


# =============================================================================
# EARTH ENGINE DOWNLOAD
# =============================================================================
def init_ee():
    try:
        import ee
    except ModuleNotFoundError:
        sys.exit(f"earthengine-api is not installed for this Python ({sys.executable}). "
                 "Run with the anaconda python, or: pip install earthengine-api")
    if not GEE_PROJECT or GEE_PROJECT.startswith(("YOUR-", "INSERT")):
        sys.exit("Set GEE_PROJECT=<your Earth Engine project ID> in the repo .env")
    try:
        ee.Initialize(project=GEE_PROJECT)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=GEE_PROJECT)
    return ee


def build_regions(ee):
    feats = []
    germany = ee.FeatureCollection("USDOS/LSIB_SIMPLE/2017").filter(
        ee.Filter.eq("country_na", "Germany")).geometry()
    for name, b in DE_LAND_BOXES.items():
        g = ee.Geometry.Rectangle(b, None, False).intersection(germany, ee.ErrorMargin(1000))
        feats.append(ee.Feature(g, {"region": name, "group": "DE_land"}))
    for name, b in OFFSHORE_BOXES.items():
        feats.append(ee.Feature(ee.Geometry.Rectangle(b, None, False), {"region": name, "group": "DE_offshore"}))
    for name, b in NEIGHBOR_BOXES.items():
        feats.append(ee.Feature(ee.Geometry.Rectangle(b, None, False), {"region": name, "group": "neighbor"}))
    return ee.FeatureCollection(feats)


def extract_runs(ee, gfs, regions, run_dates):
    ms_list = [to_ms(d) for d in run_dates]
    start, end = min(run_dates), max(run_dates) + timedelta(days=17)
    col = (gfs.filterDate(start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
           .filter(ee.Filter.inList("creation_time", ms_list))
           .filter(ee.Filter.rangeContains("forecast_hours", STEP_MIN, STEP_MAX)))

    def per_image(img):
        u = img.select("u_component_of_wind_10m_above_ground")
        v = img.select("v_component_of_wind_10m_above_ground")
        ws = u.hypot(v).rename("wind_speed_10m")               # speed computed per pixel
        im = img.select(BANDS).addBands(ws).addBands(ws.pow(3).rename("wind_speed_10m_cubed"))
        fc = im.reduceRegions(collection=regions, reducer=ee.Reducer.mean(), scale=SCALE)
        return fc.map(lambda f: f.set({
            "creation_time": img.get("creation_time"),
            "forecast_hours": img.get("forecast_hours"),
            "forecast_time": img.get("forecast_time"),
        }).setGeometry(None))

    res = col.map(per_image).flatten().getInfo()
    return [f["properties"] for f in res["features"]]


def chunk_path(chunk):
    return CACHE_DIR / f"runs_{chunk[0]:%Y%m%d}_{chunk[-1]:%Y%m%d}_s{STEP_MIN}-{STEP_MAX}.csv.gz"


def fetch_chunk(ee, gfs, regions, chunk):
    path = chunk_path(chunk)
    for attempt in range(MAX_RETRIES):
        try:
            t = time.time()
            rows = extract_runs(ee, gfs, regions, chunk)
            df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["creation_time"])
            tmp = path.with_suffix(".tmp")
            df.to_csv(tmp, index=False, compression="gzip")
            tmp.replace(path)
            return len(df), time.time() - t
        except Exception as e:
            wait = 10 * 2 ** attempt
            print(f"   error on {chunk[0]:%Y-%m-%d} (attempt {attempt + 1}): {str(e)[:120]} -> retry in {wait}s")
            time.sleep(wait)
    return -1, 0.0


def download(chunks, tag):
    todo = [c for c in chunks if not chunk_path(c).exists()]
    print(f"Sample {tag}: {sum(len(c) for c in chunks)} runs, {len(chunks)} blocks, to download: {len(todo)}")
    if not todo:
        return None
    print(f"Estimate: ~{len(todo) * 15 / N_WORKERS / 60:.0f}-{len(todo) * 25 / N_WORKERS / 60:.0f} minutes "
          "(\"Too many concurrent aggregations\" messages are normal: the script retries)")
    ee = init_ee()
    gfs = ee.ImageCollection("NOAA/GFS0P25")
    regions = build_regions(ee)
    t0, done, failed = time.time(), 0, 0
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(fetch_chunk, ee, gfs, regions, c): c for c in todo}
        for f in as_completed(futs):
            c = futs[f]
            n, dt = f.result()
            done += 1
            failed += n < 0
            el = time.time() - t0
            print(f"   [{done}/{len(todo)}] {c[0]:%Y-%m-%d}..{c[-1]:%Y-%m-%d}: {n} rows in {dt:.1f}s | "
                  f"elapsed {el / 60:.1f} min, remaining ~{el / done * (len(todo) - done) / 60:.1f} min")
    elapsed = time.time() - t0
    print(f"Download finished in {elapsed / 60:.1f} min. Failed blocks: {failed} "
          "(run the script again to retry them)")
    return {"blocks": len(todo), "seconds": elapsed, "failed": failed}


# =============================================================================
# CLEANING
# =============================================================================
RAW_VALUE_COLS = BANDS + ["wind_speed_10m", "wind_speed_10m_cubed"]
# physically IMPOSSIBLE ranges for the raw values (radiation = mean over up to 6 h,
# precipitation = accumulation over up to 6 h)
RAW_LIMITS = {
    "temperature_2m_above_ground": (-40, 50),
    "u_component_of_wind_10m_above_ground": (-50, 50),
    "v_component_of_wind_10m_above_ground": (-50, 50),
    "downward_shortwave_radiation_flux": (0, 1400),
    "total_cloud_cover_entire_atmosphere": (0, 100),
    "total_precipitation_surface": (0, 300),
    "wind_speed_10m": (0, 50),
    "wind_speed_10m_cubed": (0, 50 ** 3),
}
REGION_GROUP = {**{r: "DE_land" for r in DE_LAND_BOXES}, **{r: "DE_offshore" for r in OFFSHORE_BOXES},
                **{r: "neighbor" for r in NEIGHBOR_BOXES}}


def load_raw(runs, chunks):
    """Cached blocks exactly as downloaded from Earth Engine (no cleaning, no filling)."""
    dfs = [pd.read_csv(chunk_path(c)) for c in chunks if chunk_path(c).exists()]
    dfs = [d for d in dfs if len(d)]
    if not dfs:
        sys.exit("No data in cache.")
    df = pd.concat(dfs, ignore_index=True)
    df = df[df["creation_time"].astype("int64").isin({to_ms(d) for d in runs})]
    for c in RAW_VALUE_COLS + ["forecast_time", "group"]:   # absent column -> all missing
        if c not in df:
            df[c] = np.nan
    return df


def raw_report(raw, runs):
    """Missing data in the RAW download, before any processing or derived variable.
    Rows are compared against the full expected grid run x step x region, so a region or a
    step that is missing everywhere in a run is also detected."""
    keys = ["creation_time", "forecast_hours", "region"]
    obs = raw[keys].copy()
    obs["creation_time"] = obs["creation_time"].astype("int64")
    obs["forecast_hours"] = obs["forecast_hours"].astype("int64")
    dup = int(obs.duplicated().sum())
    expected = pd.MultiIndex.from_product(
        [[to_ms(r) for r in runs], list(range(STEP_MIN, STEP_MAX + 1)), REGION_ORDER], names=keys)
    observed = pd.MultiIndex.from_frame(obs.drop_duplicates())
    missing = expected.difference(observed).to_frame(index=False)
    unexpected = observed.difference(expected)
    miss_by_run = missing.groupby("creation_time").agg(missing_rows=("region", "size"),
                                                       steps=("forecast_hours", lambda x: sorted(set(x))),
                                                       regions=("region", "nunique"))
    miss_by_run.index = [pd.Timestamp(x, unit="ms").date() for x in miss_by_run.index]
    # per-variable counts on the raw values (temporary numeric view, nothing is stored)
    var_rows, num = [], {}
    for c in RAW_VALUE_COLS:
        x = pd.to_numeric(raw[c], errors="coerce")
        num[c] = x
        fin = x[np.isfinite(x)]
        lo, hi = RAW_LIMITS[c]
        var_rows.append({"variable": c, "missing": int(raw[c].isna().sum()),
                         "non_numeric": int((raw[c].notna() & x.isna()).sum()),
                         "infinite": int(np.isinf(x).sum()),
                         "impossible_low": int((fin < lo).sum()), "impossible_high": int((fin > hi).sum()),
                         "min": fin.min(), "median": fin.median(), "max": fin.max()})
    ct = obs["creation_time"]
    fh = obs["forecast_hours"]
    ft = pd.to_numeric(raw["forecast_time"], errors="coerce")
    u, v = num["u_component_of_wind_10m_above_ground"], num["v_component_of_wind_10m_above_ground"]
    ws, ws3 = num["wind_speed_10m"], num["wind_speed_10m_cubed"]
    p = pd.DataFrame({"reg": raw["region"], "ct": ct, "fh": fh, "p": num["total_precipitation_surface"]})
    p = p.sort_values(["reg", "ct", "fh"])
    gp = p.groupby(["reg", "ct"])
    inside = (gp["fh"].shift(1) == p["fh"] - 1) & (((p["fh"] - 1) % 6) != 0)
    consistency = {
        "forecast_time missing": int(ft.isna().sum()),
        "forecast_time != run time + step": int((ft.notna() & (ft != ct + fh * 3_600_000)).sum()),
        "unknown region names": int((~raw["region"].isin(REGION_ORDER)).sum()),
        "wrong group labels": int((raw["group"] != raw["region"].map(REGION_GROUP)).sum()),
        "wind speed < |mean wind vector| (impossible)": int((ws < np.hypot(u, v) - 1e-6).sum()),
        "mean(speed^3) < mean(speed)^3 (impossible)": int((ws3 < ws ** 3 - 1e-6 * np.maximum(1, ws ** 3)).sum()),
        "accumulated precipitation decreasing inside a 6 h window": int((inside & (p["p"] < gp["p"].shift(1) - 1e-9)).sum()),
    }
    return {
        "runs_requested": len(runs),
        "expected_rows": len(expected),
        "rows_found": len(expected) - len(missing),
        "rows_missing": len(missing),
        "duplicate_rows": dup,
        "unexpected_rows": len(unexpected),
        "missing_by_run": miss_by_run,
        "variables": pd.DataFrame(var_rows).set_index("variable"),
        "consistency": consistency,
    }


def print_raw_report(rep, log):
    title("0. RAW DATA AS DOWNLOADED (before ANY cleaning, filling or derived variable)")
    print(f"Runs requested: {rep['runs_requested']}")
    print(f"Rows expected (runs x {STEP_MAX - STEP_MIN + 1} steps x {len(REGION_ORDER)} regions): "
          f"{rep['expected_rows']:,} | found: {rep['rows_found']:,} | missing: {rep['rows_missing']:,} | "
          f"duplicates: {rep['duplicate_rows']} | unexpected: {rep['unexpected_rows']}")
    if len(rep["missing_by_run"]):
        print("Runs with missing rows (run date, missing rows, missing steps, regions affected):")
        print(rep["missing_by_run"].to_string())
    print("\nRaw values per variable (limits = physically impossible, not just unusual):")
    print(rep["variables"].to_string())
    print("\nMetadata and internal consistency (counts):")
    for k, v in rep["consistency"].items():
        print(f"   {k:<62} {v:>8,}")
    title("0b. WHAT THE CLEANING STEP CHANGED (counts on all downloaded steps)")
    for k, v in log.items():
        print(f"{k:<62} {v:>8,}")


def load_and_clean(raw):
    """From the raw blocks to the clean 'day D' table. Returns (dayD, log).
    Missing inputs stay missing (NaN): nothing is filled here. Every change is counted in log."""
    df = raw.drop_duplicates(["region", "creation_time", "forecast_hours"]).copy()
    for c in RAW_VALUE_COLS:    # non-numeric / infinite raw values (counted in section 0) -> missing
        df[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    df["forecast_hours"] = df["forecast_hours"].astype(int)
    df["run_utc"] = pd.to_datetime(df["creation_time"], unit="ms", utc=True)
    df["valid_utc"] = pd.to_datetime(df["forecast_time"], unit="ms", utc=True)

    # value of the EXACT previous step (f-1); NaN if that step is missing
    key = ["region", "creation_time"]
    prev = df[key + ["forecast_hours", RAD, PRECIP]].copy()
    prev["forecast_hours"] += 1
    prev = prev.rename(columns={RAD: "_rad_prev", PRECIP: "_precip_prev"})
    df = df.merge(prev, on=key + ["forecast_hours"], how="left")
    n = ((df["forecast_hours"] - 1) % 6) + 1

    # Radiation: GFS value at step f = mean since the last multiple of 6 h -> hourly mean
    hourly = (n * df[RAD] - (n - 1) * df["_rad_prev"]).where(n != 1, df[RAD])
    # Precipitation: accumulated since the last multiple of 6 h -> mm in the hour
    p_hourly = (df[PRECIP] - df["_precip_prev"]).where(n != 1, df[PRECIP])
    log = {
        "radiation: hourly value not computable (previous step missing)":
            int(((n != 1) & df["_rad_prev"].isna() & df[RAD].notna()).sum()),
        "radiation: negative hourly values set to 0":  int((hourly < 0).sum()),
        "radiation: hourly values 0 < x < %g W/m2 set to 0" % RAD_FLOOR_WM2:
            int(((hourly > 0) & (hourly < RAD_FLOOR_WM2)).sum()),
        "precipitation: hourly value not computable (previous step missing)":
            int(((n != 1) & df["_precip_prev"].isna() & df[PRECIP].notna()).sum()),
        "precipitation: negative hourly values set to 0": int((p_hourly < 0).sum()),
    }
    df["_rad_hourly_unclipped"] = hourly                                  # kept only for the checks
    df["radiation_raw"] = df[RAD]
    hc = hourly.clip(lower=0)
    df["radiation_wm2"] = hc.mask(hc < RAD_FLOOR_WM2, 0.0)                # NaN stays NaN
    df["precip_mm"] = p_hourly.clip(lower=0)                              # NaN stays NaN
    df = df.drop(columns=["_rad_prev", "_precip_prev"])

    # Align accumulated variables to the PRICE hour [t, t+1) that starts at valid_utc:
    # GFS step f holds the hour ENDING at t, so take the value of step f+1. Temperature, wind
    # and cloud stay instantaneous at t. (radiation_raw keeps the raw GFS value of step f.)
    acc_cols = ["radiation_wm2", "precip_mm", "_rad_hourly_unclipped"]
    nxt = df[key + ["forecast_hours"] + acc_cols].copy()
    nxt["forecast_hours"] -= 1
    df = df.drop(columns=acc_cols).merge(nxt, on=key + ["forecast_hours"], how="left")

    df = df.rename(columns={
        "temperature_2m_above_ground": "temp_c", "u_component_of_wind_10m_above_ground": "u10",
        "v_component_of_wind_10m_above_ground": "v10", "total_cloud_cover_entire_atmosphere": "cloud_pct",
        "wind_speed_10m": "ws10", "wind_speed_10m_cubed": "ws10_cubed"})

    # Keep only the 24 local hours of delivery day D (D = run date + 1)
    df["day_D"] = (df["run_utc"] + pd.Timedelta(days=1)).dt.tz_convert(None).dt.normalize()
    local = df["valid_utc"].dt.tz_convert("Europe/Berlin")
    dayD = df[local.dt.tz_localize(None).dt.normalize() == df["day_D"]].copy()
    dayD["hour_local"] = dayD["valid_utc"].dt.tz_convert("Europe/Berlin").dt.hour
    return dayD, log


def add_snow(dayD):
    """snow_mm: precipitation falling as snow. snow_on_panels_mm: simple degree-hour model
    (accumulates snow, melts with temperature > 0 C and with sunshine). Uses only forecasts.
    The accumulation restarts for each region and, if SNOW_RESET_ON_GAPS, after any gap > 25 h."""
    d = dayD.sort_values(["region", "valid_utc"]).copy()
    snow = d["precip_mm"].where(d["temp_c"] <= SNOW_TEMP_C, 0.0)
    d["snow_mm"] = snow.mask(d["precip_mm"].isna() | d["temp_c"].isna())    # NaN input -> NaN
    # seconds since 1970, independent of pandas' internal time resolution (ns, us, ms)
    tsec = ((d["valid_utc"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()
    reg = d["region"].to_numpy()
    num = d[["snow_mm", "temp_c", "radiation_wm2"]].to_numpy(dtype=float)
    out = np.zeros(len(d))
    acc, prev_r, prev_t = 0.0, None, None
    for i in range(len(d)):
        if reg[i] != prev_r or (SNOW_RESET_ON_GAPS and tsec[i] - prev_t > 25 * 3600):
            acc = 0.0
        sn, tc, rad = num[i]
        prev_r, prev_t = reg[i], tsec[i]
        if np.isnan(sn) or np.isnan(tc) or np.isnan(rad):
            out[i] = np.nan                     # missing input: no value, accumulation unchanged
            continue
        acc = max(0.0, acc + sn - MELT_MM_PER_DEGH * max(tc, 0.0) - MELT_MM_PER_100WM2 * rad / 100.0)
        out[i] = acc
    d["snow_on_panels_mm"] = out
    return d


def save_dataset(dayD, name):
    keep = ["day_D", "hour_local", "valid_utc", "region", "group", "run_utc", "forecast_hours"] + \
           [c for c in VALUE_COLS if c in dayD]
    INTERIM.mkdir(parents=True, exist_ok=True)
    out = INTERIM / f"gfs_dayD_{name}.csv.gz"
    dayD[keep].sort_values(["day_D", "valid_utc", "region"]).to_csv(out, index=False, compression="gzip")
    print(f"Dataset saved: {out.name} ({out.stat().st_size / 1e6:.1f} MB, {len(dayD):,} rows, "
          f"{dayD['day_D'].nunique()} days, {dayD['region'].nunique()} regions)")


# =============================================================================
# TERMINAL ANALYSIS
# =============================================================================
def title(t):
    print("\n" + "=" * 100 + f"\n{t}\n" + "=" * 100)


def expected_hours(day):
    t0 = pd.Timestamp(day).tz_localize("Europe/Berlin")
    t1 = (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize("Europe/Berlin")
    return int((t1 - t0).total_seconds() // 3600)


def print_overview(d, expected_days):
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", "{:.2f}".format)
    vars_ = [c for c in ["temp_c", "ws10", "u10", "v10", "radiation_wm2", "cloud_pct", "precip_mm",
                         "snow_mm", "snow_on_panels_mm"] if c in d]
    d = d.copy()
    d["date"] = d["day_D"].dt.date

    title("1. SAMPLE: DELIVERY DAYS PER YEAR")
    ed = pd.Series(pd.to_datetime(sorted(expected_days)))
    per = pd.DataFrame({"requested_days": ed.groupby(ed.dt.year).size(),
                        "first_day": ed.groupby(ed.dt.year).min().dt.date,
                        "last_day": ed.groupby(ed.dt.year).max().dt.date})
    print(per.to_string())
    print(f"Total: {len(ed)} requested days")

    title("2. DATASET LAYOUT (first 12 rows; 'long' format: 1 row = day D x local hour x region)")
    print(d[["date", "hour_local", "region", "group", "forecast_hours"] + vars_].head(12).to_string(index=False))
    print(f"\nRows: {len(d):,} = {d['date'].nunique()} days x ~24 hours x {d['region'].nunique()} regions")

    days = sorted(d["date"].unique())
    pick = ([x for x in days if x.month in (6, 7)][:1] or days[:1]) + \
           ([x for x in days if x.month in (12, 1)][:1] or days[-1:])
    for k, day in enumerate(pick):
        title(f"3.{k + 1} ONE HOUR, ALL REGIONS: {day} 12:00 local (forecast issued the day before, 00 UTC)")
        x = d[(d["date"] == day) & (d["hour_local"] == 12)].set_index("region")[["group"] + vars_]
        print(x.reindex([r for r in REGION_ORDER if r in x.index]).to_string())
    for k, day in enumerate(pick):
        title(f"4.{k + 1} ONE REGION, ALL HOURS: DE_SE (Bavaria) on {day}")
        x = d[(d["date"] == day) & (d["region"] == "DE_SE")].sort_values("valid_utc")
        print(x[["hour_local", "forecast_hours"] + vars_].to_string(index=False))

    title("5. DESCRIPTIVE STATISTICS (all hours and regions)")
    print(d[vars_].describe(percentiles=[0.05, 0.5, 0.95]).T.to_string())

    title("6. MEANS BY REGION")
    print(d.groupby("region")[vars_].mean().reindex([r for r in REGION_ORDER if r in d["region"].unique()]).to_string())

    title("7. MEANS BY SEASON (German land zones)")
    de = d[d["group"] == "DE_land"].copy()
    de["season"] = de["day_D"].dt.month.map(SEASON_OF_MONTH)
    print(de.groupby("season")[vars_].mean().reindex(SEASONS).to_string())

    title("8. WHAT A NETWORK WOULD SEE ('wide' format: 1 row = 1 hour, columns = region_variable)")
    feats = [c for c in ["ws10", "radiation_wm2", "temp_c", "cloud_pct", "precip_mm"] if c in d]
    wide = d.pivot_table(index=["date", "hour_local"], columns="region", values=feats)
    wide.columns = [f"{r}_{v}" for v, r in wide.columns]
    show = [f"{r}_{v}" for r in ["DE_NW", "OFF_NORTHSEA", "DE_SE"] for v in ["ws10", "radiation_wm2", "temp_c"]
            if f"{r}_{v}" in wide.columns]
    print(wide[show].iloc[6:18].to_string())
    print(f"\nFull matrix: {wide.shape[0]:,} hours x {wide.shape[1]} columns "
          f"({d['region'].nunique()} regions x {len(feats)} variables). Shown: 3 regions x 3 variables.")

    if "snow_on_panels_mm" in d:
        title("9. SNOW (proxy from precipitation + temperature)")
        tab = de.groupby("region").agg(
            hours_with_snowfall=("snow_mm", lambda x: int((x > 0.05).sum())),
            total_snowfall_mm=("snow_mm", "sum"),
            hours_panels_covered=("snow_on_panels_mm", lambda x: int((x > 1).sum())),
            max_snow_on_panels_mm=("snow_on_panels_mm", "max"))
        print(tab.reindex([r for r in DE_LAND_BOXES if r in tab.index]).to_string())
        print("\nHours with panels covered (> 1 mm) by season:")
        print(de.assign(cov=de["snow_on_panels_mm"] > 1).groupby("season")["cov"].sum()
              .reindex(SEASONS).fillna(0).astype(int).to_string())
        top = (de.groupby(["date", "region"])
                 .agg(snowfall_mm=("snow_mm", "sum"), panels_max_mm=("snow_on_panels_mm", "max"),
                      temp_mean=("temp_c", "mean"), radiation_mean=("radiation_wm2", "mean"))
                 .sort_values("panels_max_mm", ascending=False).head(10))
        print("\nTop 10 day-region pairs by snow on panels:")
        print(top.to_string())
        print("\nCheck against SMARD: on these days actual solar output should be low relative to forecast radiation.")


def print_quality(d, expected_days):
    """Completeness, physical limits, frozen values, jumps, night radiation, consistency across years."""
    d = d.copy()
    d["year"] = d["day_D"].dt.year
    de = d[d["group"] == "DE_land"]

    title("A. COMPLETENESS BY YEAR")
    ed = pd.Series(pd.to_datetime(sorted(expected_days)))
    rpd = d.groupby("day_D").size()                                   # rows found per day
    exp_rows = pd.Series({k: expected_hours(k) * len(REGION_ORDER) for k in rpd.index})
    bad = rpd[rpd != exp_rows]
    missing_days = sorted(set(ed.dt.normalize()) - set(rpd.index))
    vars_ = [c for c in ["temp_c", "ws10", "radiation_wm2", "cloud_pct", "precip_mm"] if c in d]
    tab = pd.DataFrame({
        "requested_days": ed.groupby(ed.dt.year).size(),
        "days_found": d.groupby("year")["day_D"].nunique(),
        "days_incomplete": pd.Series(bad.index.year).value_counts(),
        "nan_after_cleaning": d.groupby("year")[vars_].apply(lambda x: int(x.isna().sum().sum())),
    }).fillna(0).astype(int)
    tab.loc["TOTAL"] = tab.sum()
    tab["coverage_%"] = (100 * tab["days_found"] / tab["requested_days"]).round(2)
    print(tab.to_string())
    print("(23/25-hour days at daylight-saving changes are expected and NOT counted as missing.")
    print(" nan_after_cleaning: missing values are never filled; hourly radiation/precipitation is also")
    print(" NaN when the previous forecast step is missing, because it cannot be de-averaged.)")
    if missing_days:
        print("Missing days: " + ", ".join(str(x.date()) for x in missing_days))
    if len(bad):
        print("Incomplete days (rows found / expected = hours x 15 regions): "
              + ", ".join(f"{k.date()} ({int(v)}/{exp_rows[k]})" for k, v in bad.items()))

    title("B. VALUES OUTSIDE PHYSICAL LIMITS")
    limits = {"temp_c": (-35, 42), "ws10": (0, 35), "radiation_wm2": (0, 1150), "cloud_pct": (0, 100),
              "precip_mm": (0, 40)}
    rows = [{"variable": c, "min_limit": lo, "max_limit": hi, "below": int((d[c] < lo).sum()),
             "above": int((d[c] > hi).sum()), "min_found": d[c].min(), "max_found": d[c].max()}
            for c, (lo, hi) in limits.items() if c in d]
    print(pd.DataFrame(rows).to_string(index=False))

    title("C. FROZEN VALUES (same value for 6+ consecutive hours)")
    s2 = d.sort_values(["region", "valid_utc"])
    rows = []
    for c in ["temp_c", "ws10"]:
        same = s2.groupby("region")[c].diff().round(4).eq(0)
        runlen = same.groupby([s2["region"], (~same).cumsum()]).sum()
        rows.append({"variable": c, "episodes_6h_or_more": int((runlen >= 5).sum()),
                     "longest_episode_hours": int(runlen.max()) + 1 if len(runlen) else 0})
    print(pd.DataFrame(rows).to_string(index=False))

    title("D. ABNORMAL HOUR-TO-HOUR JUMPS (within the same forecast run)")
    s3 = d.sort_values(["region", "run_utc", "forecast_hours"])
    rows = []
    for c, thr in [("temp_c", 6.0), ("ws10", 8.0)]:
        jump = s3.groupby(["region", "run_utc"])[c].diff().abs()
        rows.append({"variable": c, "threshold": thr, "jumps_above": int((jump > thr).sum()),
                     "max_jump": jump.max(), "median_jump": jump.median()})
    print(pd.DataFrame(rows).to_string(index=False))

    title("E. RADIATION AT NIGHT (German zones, local hours 0-3; expected ~0)")
    night = de[de["hour_local"].isin([0, 1, 2, 3])]
    col = "_rad_hourly_unclipped" if "_rad_hourly_unclipped" in night else "radiation_wm2"
    print(f"Checked on: {'hourly radiation BEFORE clipping and the low-value floor' if col != 'radiation_wm2' else 'radiation_wm2'}")
    v = night[col]
    print(f"Night rows: {len(night):,} | != 0: {int((v != 0).sum())} | > 0: {int((v > 0).sum())} | "
          f"< 0: {int((v < 0).sum())} | min: {v.min():.1f} | max: {v.max():.1f} W/m2")

    title("F. CONSISTENCY ACROSS YEARS (German land zones, means by year and season)")
    print("Evenly spread sample: sharp jumps between neighbouring years could reveal GFS model")
    print("upgrades (FV3 in June 2019, GFS v16 in March 2021). Real weather anomalies also show up")
    print("(e.g. storms in Feb 2022, sunny spring 2020, sunny summer 2022).")
    de2 = de.copy()
    de2["season"] = de2["day_D"].dt.month.map(SEASON_OF_MONTH)
    for c, lbl in [("ws10", "10 m wind speed (m/s)"), ("radiation_wm2", "Radiation (W/m2)"),
                   ("temp_c", "Temperature (C)"), ("cloud_pct", "Cloud cover (%)")]:
        pv = de2.pivot_table(index="year", columns="season", values=c, aggfunc="mean")
        pv = pv.reindex(columns=[x for x in SEASONS if x in pv.columns])
        pv["whole_year"] = de2.groupby("year")[c].mean()
        print(f"\n{lbl}")
        print(pv.to_string())


# =============================================================================
# MAIN
# =============================================================================
class Tee:
    """Writes everything both to the terminal and to a log file."""
    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tee = Tee(OUT_DIR / "run_output.txt")
    sys.stdout = tee
    t0 = time.time()
    try:
        runs, chunks, tag = plan_chunks()
        print(f"Output folder: {OUT_DIR}")
        timing = None
        if "--no-download" not in sys.argv:
            timing = download(chunks, tag)
        t1 = time.time()
        raw = load_raw(runs, chunks)
        rep = raw_report(raw, runs)
        print("\nCleaning...")
        d, log = load_and_clean(raw)
        d = add_snow(d)
        save_dataset(d, tag)
        expected = sorted({(r + timedelta(days=1)).date() for r in runs})
        print_raw_report(rep, log)
        print_overview(d, expected)
        print_quality(d, expected)

        title("TIMING")
        if timing:
            per_block = timing["seconds"] / max(timing["blocks"], 1)
            print(f"Download: {timing['blocks']} blocks in {timing['seconds'] / 60:.1f} min "
                  f"({per_block:.1f} s per block, {N_WORKERS} parallel requests); failed blocks: {timing['failed']}")
        else:
            print("Download: nothing downloaded in this run (all blocks already in the cache)")
        print(f"Check + cleaning + analysis: {(time.time() - t1) / 60:.1f} min")
        print(f"TOTAL: {(time.time() - t0) / 60:.1f} min")
        print(f"\nDone. Files in {OUT_DIR} (log: run_output.txt)")
    except BaseException:
        import traceback
        tee.file.write("\n" + traceback.format_exc())   # errors go to stderr; keep them in the log too
        raise
    finally:
        sys.stdout = tee.stdout
        tee.file.close()


def run():
    main()


if __name__ == "__main__":
    main()
