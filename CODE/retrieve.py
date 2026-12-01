"""
retrieve.py - AI4F project: download every input and build the tidy per-source tables.

    python CODE/retrieve.py                    # all default sources, then the coverage report
    python CODE/retrieve.py smard eua          # only some sources
    python CODE/retrieve.py --force            # re-download files that are already cached
    python CODE/retrieve.py gfs                # GFS weather (needs GEE_PROJECT in .env + Earth Engine login)
    python CODE/retrieve.py entsoe_units       # per-unit generation (slow, not in the default run)
    python CODE/retrieve.py --list             # show the sources

Every run is appended to DATA/raw/retrieve_log.txt (errors included). A failing source is
reported and the next one runs. Downloads resume: cached files are not fetched again
(except the current year/week, which is refreshed).
"""
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))     # works with python -I too

from retrieval import (calendar_features, common, energy_charts, entsoe_data, eua, fuels,   # noqa: E402
                       quality, report, smard)
from retrieval.common import Tee                                                          # noqa: E402
from retrieval.config import RAW                                                          # noqa: E402

SOURCES = {   # name: (function, in default run, description)
    "smard":          (smard.run, True, "SMARD prices, load, TSO forecasts, generation (hourly)"),
    "exchanges":      (energy_charts.exchanges, True, "energy-charts commercial cross-border exchanges"),
    "capacity":       (energy_charts.capacity, True, "energy-charts installed renewables + batteries"),
    "capacity_yearly": (energy_charts.capacity_yearly, True, "energy-charts installed capacity by type, DE + 7 neighbours (yearly)"),
    "gas":          (fuels.gas, True, "Yahoo TTF=F daily"),
    "coal":           (fuels.coal, True, "World Bank coal monthly"),
    "api2":           (fuels.api2_reference, False, "Yahoo MTF=F API2 daily (reference only, dead since 2025-12)"),
    "eua":            (eua.run, True, "EEX EUA primary auctions"),
    "calendar":       (calendar_features.run, True, "holidays, bridge days, DST, 15-min regime"),
    "entsoe":         (entsoe_data.forecasts, True, "ENTSO-E day-ahead load + wind/solar forecasts, DE + neighbours"),
    "entsoe_outages": (entsoe_data.unavailability, True, "ENTSO-E unavailability of generation units DE, FR"),
    "entsoe_fr_nuclear": (entsoe_data.fr_nuclear, True, "ENTSO-E actual French nuclear generation (hourly)"),
    "entsoe_units":  (entsoe_data.units, False, "ENTSO-E actual generation per unit (slow)"),
    "gfs":            (None, False, "GFS weather via Google Earth Engine (see retrieval/gfs.py)"),
    "report":         (report.run, True, "coverage report over DATA/interim"),
    "quality":        (quality.run, True, "data-quality checks (gaps, frozen values, ranges, identities)"),
}


def run_gfs():
    from retrieval import gfs          # imported lazily: needs earthengine-api only here
    gfs.run()


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--list" in sys.argv:
        for k, (_, default, desc) in SOURCES.items():
            print(f"  {k:<15} {'default' if default else 'on request':<11} {desc}")
        return
    unknown = [a for a in args if a not in SOURCES]
    if unknown:
        sys.exit(f"Unknown source(s) {unknown}. Use --list.")
    common.FORCE = "--force" in sys.argv
    pick = args or [k for k, (_, default, _) in SOURCES.items() if default]

    tee = Tee(RAW / "retrieve_log.txt")
    sys.stdout = tee
    failed = []
    try:
        print(f"\n##### retrieve.py {' '.join(sys.argv[1:])}  ({time.strftime('%Y-%m-%d %H:%M')})")
        for name in pick:
            t = time.time()
            print(f"== {name}", flush=True)
            try:
                run_gfs() if name == "gfs" else SOURCES[name][0]()
            except (Exception, SystemExit) as e:
                failed.append(name)
                print(f"   FAILED: {e}")
                tee.file.write(traceback.format_exc())
            print(f"   ({time.time() - t:.0f}s)", flush=True)
        print(f"\nDone. Failed: {failed or 'none'}")
    finally:
        sys.stdout = tee.stdout
        tee.file.close()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
