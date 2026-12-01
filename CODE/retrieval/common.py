"""Shared helpers: HTTP with retries, caching, saving, and resampling to hourly UTC."""
import sys
import time
from pathlib import Path

import pandas as pd
import requests

from .config import USER_AGENT

FORCE = False          # set by retrieve.py --force: re-download files that already exist


def get(url, params=None, binary=False, tries=5, timeout=90):
    """GET with exponential back-off. Returns parsed JSON, or bytes if binary=True."""
    for k in range(tries):
        try:
            r = requests.get(url, params=params, headers=USER_AGENT, timeout=timeout)
            r.raise_for_status()
            return r.content if binary else r.json()
        except Exception as e:
            if k == tries - 1:
                raise RuntimeError(f"{url}: {e}") from e
            time.sleep(2 * 2 ** k)


def cached(path: Path) -> bool:
    return path.exists() and not FORCE


def save(df: pd.DataFrame, path: Path, index=False):
    """Atomic write (csv or csv.gz) so an interrupted run never leaves a half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=index, compression="gzip" if path.suffix == ".gz" else None)
    tmp.replace(path)
    return path


def to_hourly(df: pd.DataFrame, how="mean") -> pd.DataFrame:
    """Sub-hourly (15-min) UTC index -> hourly UTC; an hour is NaN unless all its values exist."""
    h = df.index.floor("h")
    out = getattr(df.groupby(h), how)().where(df.notna().groupby(h).all())
    out.index.name = "timestamp_utc"
    return out


def log(msg):
    print(f"   {msg}", flush=True)


class Tee:
    """Duplicates stdout into a log file (errors included, see retrieve.py)."""
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "a", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)

    def flush(self):
        self.stdout.flush()
        self.file.flush()
