"""ENTSO-E Transparency Platform (entsoe-py, token ENTSOE_API_TOKEN in .env).

Datasets
  forecasts      day-ahead load (6.1.B) and wind/solar (14.1.D) forecasts, DE-LU + 10 neighbours
  unavailability planned + unplanned outages of generation units (15.1.A-D), DE-LU and FR
  fr_nuclear     actual French nuclear generation (16.1.B/C, B14), hourly MW
  units          actual generation per unit > 100 MW (16.1.A), DE-LU. SLOW, not in the default run

Raw:     DATA/raw/entsoe/<dataset>/<zone>_<year>.csv.gz     one file per zone and year (resumable)
Interim: DATA/interim/entsoe_forecasts_hourly.csv.gz       MW, hourly UTC (15-min averaged)
         DATA/interim/entsoe_unavailability.csv.gz         one row per outage message and period,
                                                            with its PUBLICATION time (published_utc)

Anti-leakage: an outage message may only be used for day D if published_utc < 11:00 UTC of D-1
(12:00 CET; 10:00 UTC in summer). Turning messages into "available MW known at the auction" is
done in the dataset builder (TODO), not here.
"""
import time

import pandas as pd
import requests

from .common import cached, log, save, to_hourly
from .config import END_UTC, ENTSOE_API_TOKEN, INTERIM, RAW, START_UTC

NEIGHBOURS = ["FR", "NL", "BE", "AT", "CH", "CZ", "PL", "DK_1", "DK_2", "NO_2"]
FORECAST_ZONES = ["DE_LU"] + NEIGHBOURS
UNAVAILABILITY_ZONES = ["DE_LU", "FR"]
TZ = "Europe/Brussels"


def _client():
    if not ENTSOE_API_TOKEN:
        raise SystemExit("ENTSOE_API_TOKEN missing: put it in the repo's .env (see .env.example)")
    from entsoe import EntsoePandasClient
    return EntsoePandasClient(api_key=ENTSOE_API_TOKEN, retry_count=5, retry_delay=10)


def _years():
    for y in range(START_UTC.year, END_UTC.year + 1):
        s = max(pd.Timestamp(f"{y}-01-01", tz=TZ), START_UTC.tz_convert(TZ))
        e = min(pd.Timestamp(f"{y + 1}-01-01", tz=TZ), END_UTC.tz_convert(TZ))
        yield y, s, e


def _fetch(dataset, zone, query):
    """Runs query(start, end) per year, caches each year; the current year is always refreshed."""
    from entsoe.exceptions import NoMatchingDataError
    parts = []
    for y, s, e in _years():
        path = RAW / "entsoe" / dataset / f"{zone}_{y}.csv.gz"
        if not cached(path) or y == END_UTC.year:
            for k in range(4):                    # entsoe-py does not retry dropped/chunked connections
                try:
                    df = query(s, e)
                    df = df.to_frame() if isinstance(df, pd.Series) else df
                    break
                except NoMatchingDataError:
                    df = pd.DataFrame()
                    break
                except (requests.exceptions.ChunkedEncodingError, requests.exceptions.ConnectionError,
                        requests.exceptions.Timeout) as err:
                    if k == 3:
                        raise
                    log(f"entsoe {dataset} {zone} {y}: {type(err).__name__}, retry {k + 1}/3")
                    time.sleep(30 * (k + 1))
            save(df, path, index=True)
        d = pd.read_csv(path, index_col=0)
        if len(d):
            parts.append(d)
    return pd.concat(parts) if parts else pd.DataFrame()


def forecasts():
    c = _client()
    cols = []
    for z in FORECAST_ZONES:
        lf = _fetch("load_forecast", z, lambda s, e: c.query_load_forecast(z, start=s, end=e))
        ws = _fetch("wind_solar_forecast", z, lambda s, e: c.query_wind_and_solar_forecast(z, start=s, end=e))
        for name, d in [("load", lf), ("res", ws)]:
            if not len(d):
                log(f"entsoe {z:<6} {name}: no data")
                continue
            d.index = pd.to_datetime(d.index, utc=True)
            d = d[~d.index.duplicated(keep="last")].sort_index().apply(pd.to_numeric, errors="coerce")
            h = to_hourly(d)
            h.columns = [f"fc_{z}_" + str(col).lower().replace("forecasted load", "load").replace(" ", "_")
                         for col in h.columns]
            cols.append(h)
            log(f"entsoe {z:<6} {name}: {len(h):,} hours {h.index.min():%Y-%m-%d}..{h.index.max():%Y-%m-%d}, "
                f"columns {list(h.columns)}")
    wide = pd.concat(cols, axis=1).sort_index()
    save(wide[wide.index >= START_UTC], INTERIM / "entsoe_forecasts_hourly.csv.gz", index=True)
    log(f"-> interim/entsoe_forecasts_hourly.csv.gz: {len(wide):,} hours x {wide.shape[1]} columns")


def unavailability():
    c = _client()
    parts = []
    for z in UNAVAILABILITY_ZONES:
        d = _fetch("unavailability", z,
                   lambda s, e: c.query_unavailability_of_generation_units(z, start=s, end=e))
        if not len(d):
            continue
        d = d.reset_index().rename(columns={d.index.name or "index": "created_doc_time"})
        d["published_utc"] = pd.to_datetime(d["created_doc_time"], utc=True)
        for t in ["start", "end"]:
            d[t + "_utc"] = pd.to_datetime(d[t], utc=True)
        d["zone"] = z
        parts.append(d)
        log(f"entsoe {z:<6} unavailability: {len(d):,} message periods, "
            f"{d['production_resource_name'].nunique()} units")
    keep = ["zone", "published_utc", "start_utc", "end_utc", "businesstype", "docstatus", "revision", "mrid",
            "plant_type", "production_resource_id", "production_resource_name", "nominal_power", "avail_qty"]
    u = pd.concat(parts)
    u = u[[k for k in keep if k in u]].sort_values(["zone", "published_utc"])
    save(u, INTERIM / "entsoe_unavailability.csv.gz")
    log(f"-> interim/entsoe_unavailability.csv.gz: {len(u):,} rows")


def fr_nuclear():
    """Actual French nuclear generation (16.1.B/C, psrType B14), hourly MW. Use the D-2 daily mean."""
    c = _client()

    def query(s, e):
        d = c.query_generation("FR", start=s, end=e, psr_type="B14")
        if isinstance(d.columns, pd.MultiIndex):             # (type, Actual Aggregated/Consumption)
            d = d.xs("Actual Aggregated", axis=1, level=1)
        return d.iloc[:, 0].rename("gen_FR_nuclear")

    d = _fetch("generation_fr_nuclear", "FR", query)
    d.index = pd.to_datetime(d.index, utc=True)
    d = d[~d.index.duplicated(keep="last")].sort_index().apply(pd.to_numeric, errors="coerce")
    h = to_hourly(d)
    h = h[h.index >= START_UTC]
    save(h, INTERIM / "entsoe_fr_nuclear_hourly.csv.gz", index=True)
    log(f"-> interim/entsoe_fr_nuclear_hourly.csv.gz: {len(h):,} hours "
        f"{h.index.min():%Y-%m-%d}..{h.index.max():%Y-%m-%d}, missing {h.iloc[:, 0].isna().sum():,}")


def units():
    """Actual generation per unit (DE-LU). Many requests; run on its own: retrieve.py entsoe_units."""
    c = _client()
    d = _fetch("generation_per_unit", "DE_LU",
               lambda s, e: c.query_generation_per_plant("DE_LU", start=s, end=e, include_eic=True))
    log(f"entsoe DE_LU generation per unit: {d.shape}")


def run():
    forecasts()
    unavailability()
