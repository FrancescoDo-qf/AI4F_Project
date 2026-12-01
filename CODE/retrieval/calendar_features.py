"""Calendar per delivery day (local German date): public holidays (national and population-weighted
share across the 16 states), bridge days, weekday, DST and the 15-min market regime.

Interim: DATA/interim/calendar_daily.csv
"""
import holidays
import pandas as pd

from .common import log, save
from .config import END_UTC, INTERIM

# Population by state, millions (Destatis 2023, rounded); weights for the holiday share
STATE_POP = {"BW": 11.3, "BY": 13.4, "BE": 3.8, "BB": 2.6, "HB": 0.7, "HH": 1.9, "HE": 6.4, "MV": 1.6,
             "NI": 8.1, "NW": 18.1, "RP": 4.2, "SL": 1.0, "SN": 4.1, "ST": 2.2, "SH": 3.0, "TH": 2.1}
PARTIAL = {"BY": {"08-15": 0.6}}     # Assumption Day: Catholic-majority municipalities only (~60%)
QUARTER_HOUR_START = pd.Timestamp("2025-10-01")   # SDAC day-ahead in 15-min MTUs


def run():
    days = pd.date_range("2018-10-01", END_UTC.tz_convert(None).normalize(), freq="D")
    years = range(days.min().year, days.max().year + 1)
    national = holidays.Germany(years=years)
    share = pd.Series(0.0, index=days)
    for st, pop in STATE_POP.items():
        cal = holidays.Germany(years=years, subdiv=st)
        w = pd.Series([1.0 if d in cal else PARTIAL.get(st, {}).get(d.strftime("%m-%d"), 0.0) for d in days],
                      index=days)
        share += w * pop / sum(STATE_POP.values())
    df = pd.DataFrame(index=days)
    df.index.name = "day"
    df["weekday"] = df.index.weekday
    df["is_weekend"] = df["weekday"] >= 5
    df["holiday_national"] = [d in national for d in days]
    df["holiday_name"] = [national.get(d, "") for d in days]
    df["holiday_share_pop"] = share.round(3)          # 0..1, share of population on holiday
    off = df["is_weekend"] | (df["holiday_share_pop"] > 0.5)
    df["bridge_day"] = (~off) & off.shift(1, fill_value=False) & off.shift(-1, fill_value=False)
    df["christmas_period"] = (((df.index.month == 12) & (df.index.day >= 24))
                              | ((df.index.month == 1) & (df.index.day <= 1)))
    df["hours_in_day"] = [int(((pd.Timestamp(d) + pd.Timedelta(days=1)).tz_localize("Europe/Berlin")
                               - pd.Timestamp(d).tz_localize("Europe/Berlin")).total_seconds() // 3600)
                          for d in days]
    df["quarter_hour_regime"] = df.index >= QUARTER_HOUR_START
    save(df, INTERIM / "calendar_daily.csv", index=True)
    log(f"-> interim/calendar_daily.csv: {len(df)} days, {int(df['holiday_national'].sum())} national "
        f"holidays, {int(df['bridge_day'].sum())} bridge days, "
        f"DST days: {df['hours_in_day'].value_counts().to_dict()}")
