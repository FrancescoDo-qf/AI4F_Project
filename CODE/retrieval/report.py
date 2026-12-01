"""Coverage report over every table in DATA/interim (rows, period, missing values, longest gap).
Printed and saved to DATA/interim/coverage_report.txt. Counts only: nothing is changed."""
import pandas as pd

from .common import log
from .config import INTERIM

TIME_COLS = ["timestamp_utc", "day", "date", "month", "day_D"]


def _table(path):
    d = pd.read_csv(path, low_memory=False)
    tcol = next((c for c in TIME_COLS if c in d), None)
    if tcol is None:
        return f"{path.name}: no time column", None
    t = pd.to_datetime(d[tcol], utc=(tcol == "timestamp_utc"))
    head = f"{path.name}: {len(d):,} rows, {t.min()} .. {t.max()}"
    if tcol == "timestamp_utc":
        grid = pd.date_range(t.min(), t.max(), freq="h")
        head += f" | hours missing from grid: {len(grid.difference(pd.DatetimeIndex(t))):,}"
    rows = []
    for c in d.columns:
        if c == tcol or d[c].dtype == object:
            continue
        m = d[c].isna().to_numpy()
        longest, cur = 0, 0
        for x in m:
            cur = cur + 1 if x else 0
            longest = max(longest, cur)
        valid = t[~m]
        rows.append({"column": c, "missing": int(m.sum()), "missing_%": round(100 * m.mean(), 2),
                     "longest_gap_rows": longest,
                     "first_valid": valid.min() if len(valid) else None,
                     "last_valid": valid.max() if len(valid) else None})
    return head, pd.DataFrame(rows)


def run():
    files = sorted(p for p in INTERIM.glob("*.csv*") if not p.name.endswith(".tmp"))
    out = []
    for p in files:
        head, tab = _table(p)
        out.append("=" * 100 + "\n" + head)
        if tab is not None and len(tab):
            out.append(tab.to_string(index=False))
    text = "\n".join(out)
    print(text)
    (INTERIM / "coverage_report.txt").write_text(text + "\n")
    log(f"-> interim/coverage_report.txt ({len(files)} tables)")
