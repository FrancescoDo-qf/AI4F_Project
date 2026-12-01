"""SMARD (Bundesnetzagentur) chart_data API: prices, load, TSO forecasts, generation by fuel.

Raw:     DATA/raw/smard/<column>.csv.gz        one file per series, as delivered (UTC hour starts)
Interim: DATA/interim/smard_hourly.csv.gz      all series side by side, index timestamp_utc

Known issues (checked Nov 2026): load_forecast missing for 842 h in Oct-Dec 2018 and 8 days in
2022-23; wind/solar forecasts miss the repeated hour on October DST days; nuclear empty after
the phase-out on 15 Apr 2023 (set to 0 in build()); price_PL_257 starts 19 Nov 2019 (market coupling), price_PL_258 earlier.
"""
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .common import cached, get, log, save
from .config import INTERIM, RAW, START_UTC

URL = "https://www.smard.de/app/chart_data/{f}/{region}/"
REGION = "DE-LU"

SERIES = {   # SMARD filter id: column name
    # target and prices (EUR/MWh)
    4169: "price_DE_LU",
    4996: "price_BE", 252: "price_DK1", 253: "price_DK2", 254: "price_FR", 256: "price_NL",
    4997: "price_NO2", 4170: "price_AT", 257: "price_PL_257", 258: "price_PL_258",
    259: "price_CH", 261: "price_CZ",
    # load (MWh per hour)
    410: "load_actual", 4359: "residual_load_actual", 411: "load_forecast",
    # TSO day-ahead generation forecasts
    123: "wind_onshore_forecast", 3791: "wind_offshore_forecast", 125: "solar_forecast",
    5097: "wind_solar_forecast", 715: "gen_forecast_other",
    # actual generation by fuel
    1223: "gen_lignite", 4069: "gen_hard_coal", 4071: "gen_gas", 1224: "gen_nuclear",
    1225: "gen_wind_offshore", 4067: "gen_wind_onshore", 4068: "gen_solar", 4066: "gen_biomass",
    1226: "gen_hydro", 4070: "gen_pumped_storage", 1227: "gen_other_conventional",
    1228: "gen_other_renewable",
}


def _series(fid, name, workers=6):
    """Downloads one series. If it is cached, only the weeks from 14 days before its last value
    are fetched again (new data + late revisions) and merged into the cache."""
    path = RAW / "smard" / f"{name}.csv.gz"
    base = URL.format(f=fid, region=REGION)
    old = None
    cut = START_UTC.value // 10**6 - 7 * 86_400_000
    if cached(path):
        old = pd.read_csv(path, parse_dates=["timestamp_utc"])
        last = old.dropna(subset=[name])["timestamp_utc"].max()
        cut = last.value // 10**6 - 14 * 86_400_000
    weeks = [t for t in get(base + "index_hour.json")["timestamps"] if t >= cut]
    with ThreadPoolExecutor(workers) as ex:
        parts = list(ex.map(lambda t: get(base + f"{fid}_{REGION}_hour_{t}.json")["series"], weeks))
    df = pd.DataFrame([r for p in parts for r in p], columns=["ts_ms", name])
    df.insert(0, "timestamp_utc", pd.to_datetime(df.pop("ts_ms"), unit="ms", utc=True))
    if old is not None:
        df = pd.concat([old, df])                            # fresh values win over cached ones
    df = df.drop_duplicates("timestamp_utc", keep="last").sort_values("timestamp_utc")
    save(df[df["timestamp_utc"] >= START_UTC], path)
    return path, f"{len(weeks)} weeks {'refreshed' if old is not None else 'downloaded'}, " \
                 f"{df[name].notna().sum():,} values"


def download(only=None):
    for fid, name in SERIES.items():
        if only and name not in only:
            continue
        _, msg = _series(fid, name)
        log(f"smard {fid:>5} {name:<24} {msg}")


def build():
    frames = [pd.read_csv(RAW / "smard" / f"{n}.csv.gz", parse_dates=["timestamp_utc"])
              .set_index("timestamp_utc") for n in SERIES.values()]
    wide = pd.concat(frames, axis=1).sort_index()
    wide = wide[wide.notna().any(axis=1) | (wide.index <= pd.Timestamp.now(tz="UTC"))]  # drop empty future rows
    wide["gen_nuclear"] = wide["gen_nuclear"].where(wide.index < "2023-04-16", 0.0)    # phase-out: NaN -> 0
    save(wide, INTERIM / "smard_hourly.csv.gz", index=True)
    log(f"-> interim/smard_hourly.csv.gz: {len(wide):,} hours x {wide.shape[1]} series")


def run():
    download()
    build()
