"""EU ETS allowance prices from the EEX primary auctions (~4 auctions per week).

Raw:     DATA/raw/eua/auction-report-2012-2025.zip, DATA/raw/eua/auction-report-<year>.xlsx
Interim: DATA/interim/eua_auctions.csv     every auction (aviation flagged)
         DATA/interim/eua_daily.csv        ETS1 EUA only, volume-weighted price per auction day

Known gaps: 3-4 weeks every January, 46 days Dec 2020 - Jan 2021 (start of Phase 4).
The yearly files change layout: "Time" vs "Auction Time", a "Certificate" column in one year,
a "Status" column from 2020; the parser finds columns by name.
"""
import io
import zipfile

import pandas as pd

from .common import cached, get, log, save
from .config import END_UTC, INTERIM, RAW

HIST = ("https://www.eex.com/fileadmin/EEX/Downloads/Markets/Environmentals/"
        "EUA_Emission_Spot_Primary_Market_Auction_Report/Archive_Reports/"
        "emission-spot-primary-market-auction-report-2012-2025-data.zip")
CURRENT = "https://public.eex-group.com/eex/eua-auction-report/emission-spot-primary-market-auction-report-{y}-data.xlsx"


def _download():
    out = RAW / "eua"
    out.mkdir(parents=True, exist_ok=True)
    z = out / "auction-report-2012-2025.zip"
    if not cached(z):
        z.write_bytes(get(HIST, binary=True))
    files = {}
    with zipfile.ZipFile(z) as zf:
        files.update({n: zf.read(n) for n in zf.namelist() if n.lower().endswith((".xls", ".xlsx"))})
    for y in range(2026, END_UTC.year + 1):                  # years after the history zip
        p = out / f"auction-report-{y}.xlsx"
        p.write_bytes(get(CURRENT.format(y=y), binary=True))
        files[p.name] = p.read_bytes()
    return files


def _parse_sheet(x):
    hit = x.index[x.apply(lambda r: r.astype(str).str.strip().eq("Date").any(), axis=1)]
    if not len(hit):
        return None
    t = x.iloc[hit[0] + 1:].copy()
    t.columns = [str(c).strip() for c in x.iloc[hit[0]]]
    t = t.loc[:, ~t.columns.duplicated()]
    col = lambda start: [c for c in t.columns if c.startswith(start)][0]
    cert = t["Certificate"].astype(str) if "Certificate" in t else ""
    return pd.DataFrame({
        "date": pd.to_datetime(t["Date"], errors="coerce"),
        "time": t[[c for c in t.columns if "Time" in c][0]].astype(str),
        "auction": t["Auction Name"].astype(str),
        "contract": t["Contract"].astype(str) + " " + cert,
        "status": t["Status"].astype(str) if "Status" in t else "n/a",
        "price_eur_t": pd.to_numeric(t[col("Auction Price")], errors="coerce"),
        "volume_t": pd.to_numeric(t[col("Auction Volume")], errors="coerce"),
    }).dropna(subset=["date"])


def run():
    parts = []
    for name, blob in _download().items():
        xl = pd.ExcelFile(io.BytesIO(blob))
        for sh in xl.sheet_names:
            if "caption" in sh.lower() or "ets2" in sh.lower().replace(" ", ""):
                continue
            p = _parse_sheet(xl.parse(sh, header=None))
            if p is not None:
                parts.append(p)
    a = pd.concat(parts).drop_duplicates(["date", "time", "auction"]).sort_values(["date", "time"])
    a["is_aviation"] = (a["auction"].str.contains("aviation|EUAA", case=False)
                        | a["contract"].str.contains(r"EUAA|AA\b"))
    save(a, INTERIM / "eua_auctions.csv")
    ok = a[~a["is_aviation"] & a["price_eur_t"].notna() & (a["date"] >= "2018-01-01")]
    daily = (ok.assign(pv=ok["price_eur_t"] * ok["volume_t"]).groupby("date")
               .agg(pv=("pv", "sum"), volume_t=("volume_t", "sum"), n_auctions=("auction", "size")))
    daily.insert(0, "eua_eur_t", daily.pop("pv") / daily["volume_t"])
    save(daily, INTERIM / "eua_daily.csv", index=True)
    gaps = daily.index.to_series().diff().dt.days
    log(f"-> interim/eua_daily.csv: {len(daily)} auction days up to {daily.index.max():%Y-%m-%d}; "
        f"gaps > 10 d: {[(f'{i:%Y-%m-%d}', int(g)) for i, g in gaps[gaps > 10].items()]}")
