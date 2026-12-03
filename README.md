# AI for Finance project: DE-LU day-ahead price forecasting with a merit-order network

## Quick start: get the data and run the models (no download from the sources needed)

The cleaned tables are shared as **data v1** (`AI4F_data_v1.zip`, 92 MB, downloaded on 3 Dec 2026,
HSG account needed):
https://universitaetstgallen-my.sharepoint.com/:f:/g/personal/josehector_talaverabejar_student_unisg_ch/IgAi1_k1ffKeQJHfLGJLYa6GAUCXouaF9eyiGP23_E6YfQU?e=ghLQjS

1. Download and unzip `AI4F_data_v1.zip`. It contains a folder `interim` (on Windows, "Extract All" may put it
   inside an extra folder `AI4F_data_v1`).
2. Move the folder `interim` into this repository, so the files are in `DATA/interim/` (e.g. `DATA/interim/smard_hourly.csv.gz`).
3. `pip install -r requirements.txt`
4. Run `CODE/train_block_a.py` (as a script, or cell by cell with the repository root or `CODE/` as working directory).

`README_DATA.txt` in the zip lists every file, its source, known gaps and SHA-256 checksums.
Not in v1: the three ENTSO-E tables (need a token; planned for v2). To rebuild everything from the
sources instead, see "Data retrieval" below.

## Data retrieval

```bash
pip install -r requirements.txt   # use the same Python for every command (e.g. anaconda)
cp .env.example .env              # fill in ENTSOE_API_TOKEN (and GEE_PROJECT for weather)
python CODE/retrieve.py --list    # available sources
python CODE/retrieve.py           # download everything (resumes) + coverage + quality report
python CODE/retrieve.py quality   # only re-run the data-quality checks
python CODE/retrieve.py gfs       # GFS weather (~1 h): needs GEE_PROJECT + `earthengine authenticate`
```

`GEE_PROJECT` is the **project ID** of a Google Cloud project registered for Earth Engine
(https://code.earthengine.google.com/register, free for noncommercial use), not an API key.
ENTSO-E is slow and sometimes drops connections: re-running resumes from the cached years.

| Folder | Content |
|---|---|
| `DATA/raw/` | files exactly as downloaded, never edited (not committed) |
| `DATA/interim/` | one tidy table per source: hourly tables indexed by `timestamp_utc` (hour start, UTC), daily/monthly tables by date; nothing filled (not committed) |
| `DATA/interim/coverage_report.txt` | rows, period, missing values and longest gap per column |
| `DATA/interim/quality_report.txt` | OK / INFO / WARN per check over the sample 1 Oct 2018 – 31 Oct 2026: gaps, frozen values, physical ranges, identities, anti-leakage of GFS runs |

| Source | Module | Interim table | Frequency |
|---|---|---|---|
| SMARD: DE + 10 foreign prices, load, residual load, TSO forecasts, generation by fuel | `smard.py` | `smard_hourly.csv.gz` | hourly |
| energy-charts: commercial cross-border exchanges (+ = import) | `energy_charts.py` | `exchanges_hourly.csv.gz` | hourly (from 15 min) |
| energy-charts: installed renewables + batteries (DE) | `energy_charts.py` | `capacity_monthly.csv` | monthly |
| energy-charts: installed capacity by type, DE + FR NL BE AT PL CZ DK | `energy_charts.py` | `capacity_yearly.csv` | yearly |
| Yahoo TTF=F (NYMEX Dutch TTF) | `fuels.py` | `ttf_daily.csv` | daily |
| World Bank Pink Sheet coal (AUS, SA) | `fuels.py` | `coal_monthly.csv` | monthly |
| EEX EUA primary auctions | `eua.py` | `eua_daily.csv`, `eua_auctions.csv` | auction days |
| ENTSO-E day-ahead load + wind/solar forecasts, DE + 10 neighbours | `entsoe_data.py` | `entsoe_forecasts_hourly.csv.gz` | hourly (from 15 min) |
| ENTSO-E unavailability of generation units, DE + FR | `entsoe_data.py` | `entsoe_unavailability.csv.gz` | per message |
| ENTSO-E actual French nuclear generation | `entsoe_data.py` | `entsoe_fr_nuclear_hourly.csv.gz` | hourly (from 15 min) |
| Holidays (population-weighted), bridge days, DST, 15-min regime | `calendar_features.py` | `calendar_daily.csv` | daily |
| GFS 00 UTC run of D-1, 15 regions (Google Earth Engine) | `gfs.py` | `gfs_dayD_<period>.csv.gz` | hourly |

What each input may be used for (anti-leakage lags) is listed in `CODE/retrieval/config.py`
(`AVAILABILITY`); the dataset builder applies them.

Known data issues are documented at the top of each module; `quality.py` checks them on every run.
