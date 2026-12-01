"""Fuel prices: gas (Yahoo TTF=F, daily) and coal (World Bank Pink Sheet, monthly).

Raw:     DATA/raw/fuels/yahoo_<symbol>.json, DATA/raw/fuels/worldbank_CMO_monthly.xlsx
Interim: DATA/interim/ttf_daily.csv            EUR/MWh, exchange-local dates, no filling
         DATA/interim/coal_monthly.csv         USD/t (Australian, South African) + EU gas USD/MMBtu
         DATA/interim/api2_yahoo_daily.csv     kept for reference only: NO prices after 26 Dec 2025
                                               and ~100% zero-volume days since 2023 -> do not use

Notes: TTF=F is the NYMEX-listed Dutch TTF future (not ICE Endex); it has roll jumps at month
end, ~290 zero-volume days and is missing on US holidays.
"""
import io
import json
import re

import pandas as pd

from .common import get, log, save
from .config import END_UTC, INTERIM, RAW

WB_LANDING = "https://www.worldbank.org/en/research/commodity-markets"


def _yahoo(symbol, out_name):
    p1 = int(pd.Timestamp("2018-01-01", tz="UTC").timestamp())
    p2 = int(END_UTC.timestamp())
    d = get(f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
            params={"period1": p1, "period2": p2, "interval": "1d"})
    raw = RAW / "fuels" / f"yahoo_{symbol.replace('=', '_')}.json"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text(json.dumps(d))
    r = d["chart"]["result"][0]
    q = r["indicators"]["quote"][0]
    tz = r["meta"]["exchangeTimezoneName"]
    df = pd.DataFrame({"date": pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert(tz).date,
                       **{k: q[k] for k in ["open", "high", "low", "close", "volume"]}})
    df["zero_volume"] = df["volume"].fillna(0).eq(0)
    save(df, INTERIM / f"{out_name}.csv")
    log(f"{symbol} -> interim/{out_name}.csv: {len(df)} days {df['date'].min()}..{df['date'].max()} "
        f"({r['meta'].get('currency')}, {r['meta'].get('exchangeName')}), "
        f"zero-volume days {int(df['zero_volume'].sum())}, NaN close {int(df['close'].isna().sum())}")


def gas():
    _yahoo("TTF=F", "ttf_daily")


def coal():
    # The Pink Sheet URL changes every month: read the current link from the landing page
    html = get(WB_LANDING, binary=True).decode("utf-8", "ignore")
    url = re.search(r'https://thedocs\.worldbank\.org/[^"]*CMO-Historical-Data-Monthly\.xlsx', html).group(0)
    blob = get(url, binary=True)
    (RAW / "fuels").mkdir(parents=True, exist_ok=True)
    (RAW / "fuels" / "worldbank_CMO_monthly.xlsx").write_bytes(blob)
    x = pd.read_excel(io.BytesIO(blob), sheet_name="Monthly Prices", header=None)
    head = x.index[x.apply(lambda r: r.astype(str).str.contains("Coal, Australian").any(), axis=1)][0]
    names = [str(c).strip() for c in x.iloc[head]]       # pandas 3: astype(str) keeps NaN
    data = x.iloc[head + 1:]
    data = data[data[0].astype(str).str.match(r"^\d{4}M\d{2}$")]
    out = pd.DataFrame({"month": pd.to_datetime(data[0].astype(str).str.replace("M", "-"), format="%Y-%m")})
    rename = {"Coal, Australian": "coal_aus_usd_t", "Coal, South African **": "coal_saf_usd_t",
              "Natural gas, Europe": "gas_eu_usd_mmbtu"}
    for i, n in enumerate(names):
        if n in rename:
            out[rename[n]] = pd.to_numeric(data[i], errors="coerce").to_numpy()
    out = out[out["month"] >= "2017-01-01"]
    save(out, INTERIM / "coal_monthly.csv")
    log(f"World Bank -> interim/coal_monthly.csv: {len(out)} months up to {out['month'].max():%Y-%m}")


def api2_reference():
    _yahoo("MTF=F", "api2_yahoo_daily")


def run():
    gas()
    coal()
    api2_reference()
