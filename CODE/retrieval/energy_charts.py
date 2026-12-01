"""energy-charts.info (Fraunhofer ISE) API: commercial cross-border exchanges and installed capacity.

Raw:     DATA/raw/energy_charts/cbet_<year>.csv.gz      15-min (hourly in early years), GW
         DATA/raw/energy_charts/installed_power_monthly.json
         DATA/raw/energy_charts/installed_power_yearly_<country>.json
Interim: DATA/interim/exchanges_hourly.csv.gz          GW, + = import into DE (checked: DE is a net
                                                        exporter 2018-22, net importer 2023-25)
         DATA/interim/capacity_monthly.csv              GW, renewables + batteries only (DE)
         DATA/interim/capacity_yearly.csv               GW, all types, DE + FR NL BE AT PL CZ DK
"""
import json
import time

import pandas as pd

from .common import cached, get, log, save, to_hourly
from .config import END_UTC, INTERIM, RAW, START_UTC

API = "https://api.energy-charts.info"


def exchanges():
    parts = []
    for y in range(START_UTC.year, END_UTC.year + 1):
        path = RAW / "energy_charts" / f"cbet_{y}.csv.gz"
        if not cached(path) or y == END_UTC.year:          # current year is always refreshed
            d = get(f"{API}/cbet", params={"country": "de", "start": f"{y}-01-01", "end": f"{y}-12-31"})
            df = pd.DataFrame({c["name"]: c["data"] for c in d["countries"]})
            df.insert(0, "timestamp_utc", pd.to_datetime(d["unix_seconds"], unit="s", utc=True))
            save(df, path)
            log(f"cbet {y}: {len(df):,} rows, {df.shape[1] - 1} columns")
        parts.append(pd.read_csv(path, parse_dates=["timestamp_utc"]))
    df = pd.concat(parts).drop_duplicates("timestamp_utc").set_index("timestamp_utc").sort_index()
    hourly = to_hourly(df[df.index >= START_UTC])
    hourly.columns = ["exch_" + c.lower().replace(" ", "_") for c in hourly.columns]
    save(hourly, INTERIM / "exchanges_hourly.csv.gz", index=True)
    log(f"-> interim/exchanges_hourly.csv.gz: {len(hourly):,} hours, {list(hourly.columns)}")


def capacity():
    raw = RAW / "energy_charts" / "installed_power_monthly.json"
    raw.parent.mkdir(parents=True, exist_ok=True)
    d = get(f"{API}/installed_power",
            params={"country": "de", "time_step": "monthly", "installation_decommission": "false"})
    raw.write_text(json.dumps(d))
    df = pd.DataFrame({p["name"]: p["data"] for p in d["production_types"]})
    df.insert(0, "month", pd.to_datetime(d["time"], format="%m.%Y"))
    df.columns = ["month"] + ["cap_" + c.lower().replace(" ", "_").replace("(", "").replace(")", "")
                              for c in df.columns[1:]]
    save(df, INTERIM / "capacity_monthly.csv")
    log(f"-> interim/capacity_monthly.csv: {len(df)} months, {list(df.columns[1:])}")


YEARLY_COUNTRIES = ["de", "fr", "nl", "be", "at", "pl", "cz", "dk"]
YEARLY_TYPES = {   # energy-charts name -> short column name (other types are dropped)
    "Nuclear": "nuclear", "Fossil brown coal / lignite": "lignite", "Fossil hard coal": "hard_coal",
    "Fossil gas": "gas", "Fossil oil": "oil", "Hydro": "hydro", "Hydro Run-of-River": "hydro_ror",
    "Hydro water reservoir": "hydro_reservoir", "Hydro pumped storage": "hydro_pumped_storage",
    "Biomass": "biomass", "Wind onshore": "wind_onshore", "Wind offshore": "wind_offshore",
    "Solar AC": "solar_ac", "Solar DC": "solar_dc",
}


def capacity_yearly():
    """Installed capacity per year and type, DE + 7 neighbours (monthly exists only for DE).
    Conventional DE capacity and foreign wind/PV come from here. 'planned' target series are dropped.
    Anti-leakage: use the value of year Y-1 for delivery days in year Y (see config.AVAILABILITY)."""
    frames = []
    for i, c in enumerate(YEARLY_COUNTRIES):
        if i:
            time.sleep(3)                                  # the API answers 429 to fast request bursts
        raw = RAW / "energy_charts" / f"installed_power_yearly_{c}.json"
        raw.parent.mkdir(parents=True, exist_ok=True)
        d = get(f"{API}/installed_power",
                params={"country": c, "time_step": "yearly", "installation_decommission": "false"})
        raw.write_text(json.dumps(d))
        df = pd.DataFrame({YEARLY_TYPES[p["name"]]: p["data"] for p in d["production_types"]
                           if p["name"] in YEARLY_TYPES}, index=pd.Index(d["time"], name="year").astype(int))
        df.columns = [f"cap_{c}_{t}" for t in df.columns]
        df = df.dropna(how="all")
        frames.append(df)
        log(f"capacity {c}: {df.index.min()}..{df.index.max()}, {[t.split('_', 2)[2] for t in df.columns]}")
    wide = pd.concat(frames, axis=1).sort_index()
    wide.insert(0, "date", pd.to_datetime(wide.index.astype(str) + "-01-01").date)
    save(wide.reset_index(), INTERIM / "capacity_yearly.csv")
    log(f"-> interim/capacity_yearly.csv: years {wide.index.min()}..{wide.index.max()}, {wide.shape[1] - 1} columns, GW")


def run():
    exchanges()
    capacity()
    capacity_yearly()
