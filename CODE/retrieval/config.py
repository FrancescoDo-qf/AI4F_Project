"""Paths, sample period, credentials and the anti-leakage availability rules (spec section 4)."""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]          # repository root
RAW = ROOT / "DATA" / "raw"                          # files exactly as downloaded (never edited)
INTERIM = ROOT / "DATA" / "interim"                  # tidy tables, one per source (UTC, no filling)

# Sample: DE-LU bidding zone starts with delivery day 1 Oct 2018 (00:00 CEST = 30 Sep 22:00 UTC)
START_UTC = pd.Timestamp("2018-09-30 22:00", tz="UTC")
END_UTC = pd.Timestamp.now(tz="UTC").normalize() + pd.Timedelta(days=2)   # includes tomorrow's auction
# Modelling sample (project spec): delivery days 1 Oct 2018 .. 31 Oct 2026 (end = 1 Nov 00:00 CET)
SAMPLE_START_UTC = START_UTC
SAMPLE_END_UTC = pd.Timestamp("2026-10-31 23:00", tz="UTC")                # exclusive

USER_AGENT = {"User-Agent": "Mozilla/5.0 (AI4F research script)"}


def _load_env():
    """Reads KEY=VALUE lines from the repo's .env (never printed, never committed)."""
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                v = v.split(" #", 1)[0].strip().strip('"').strip("'")       # drop inline comments
                if v:
                    os.environ.setdefault(k.strip(), v)


_load_env()
ENTSOE_API_TOKEN = os.environ.get("ENTSOE_API_TOKEN", "")
GEE_PROJECT = os.environ.get("GEE_PROJECT", "")

# -----------------------------------------------------------------------------
# What may be used to forecast delivery day D (auction closes 12:00 CET on D-1).
# lag_days = latest calendar day whose values are allowed: 0 = values for D itself
# (forecasts), 1 = up to D-1, 2 = up to D-2. Used later by the dataset builder.
# -----------------------------------------------------------------------------
AVAILABILITY = {
    "price_DE_LU":            {"lag_days": 1, "note": "D-1 prices known since D-2 auction"},
    "price_foreign":          {"lag_days": 1, "note": "D prices come from the same coupled auction"},
    "exchanges":              {"lag_days": 2, "note": "commercial exchanges of D are an auction outcome"},
    "generation_actual":      {"lag_days": 2, "note": "D-1 only partly known at noon"},
    "load_actual":            {"lag_days": 2, "note": "also the lambda_1 TARGET for day D (training only)"},
    "load_forecast":          {"lag_days": 0, "note": "published >= 2 h before the auction"},
    "wind_solar_forecast":    {"lag_days": 0, "note": "FLAG: legal deadline is after the auction; ablation"},
    "gfs":                    {"lag_days": 0, "note": "00 UTC run of D-1, available ~04-05 UTC"},
    "ttf":                    {"lag_days": 2, "note": "last settlement available at D-2"},
    "coal_monthly":           {"lag_days": 31, "note": "World Bank monthly, use previous month"},
    "eua":                    {"lag_days": 2, "note": "last auction at or before D-2"},
    "capacity_monthly":       {"lag_days": 31, "note": "use previous month"},
    "capacity_yearly":        {"lag_days": 366, "note": "use previous year's value (current year is revised)"},
    "fr_nuclear":             {"lag_days": 2, "note": "actual generation; use the D-2 daily mean"},
    "entsoe_forecasts":       {"lag_days": 0, "note": "neighbours' day-ahead forecasts; same caveat as TSO"},
    "entsoe_unavailability":  {"lag_days": None, "note": "use only messages PUBLISHED before 12:00 CET D-1"},
    "calendar":               {"lag_days": 0, "note": "deterministic"},
}
