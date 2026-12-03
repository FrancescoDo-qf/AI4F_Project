# Data: what exists, where it is, how it is structured

The data files are **not** in Git (`DATA/raw/`, `DATA/interim/` are ignored). Get them as **data v1**
(see the main README, "Quick start") or rebuild them with `python CODE/retrieve.py`.

- `DATA/raw/`: files exactly as downloaded (only needed to rebuild).
- `DATA/interim/`: one tidy table per source. **This is what the models read.**
- Time stamps: hourly tables are indexed by `timestamp_utc` (SMARD, exchanges) or `valid_utc` (GFS),
  always the **start** of the hour in **UTC**. Daily/monthly tables by local date.
- Nothing is filled or interpolated: missing values stay missing (`quality_report.txt` lists them).
- Before an input is used to forecast delivery day D (auction at 12:00 CET on D-1), apply its
  timing rule from `CODE/retrieval/config.py` (`AVAILABILITY`). Summary in the last column below.

## Data v1 (3 Dec 2026)

| File | Content | Frequency, key | Units | Period | Timing rule for day D |
|---|---|---|---|---|---|
| `smard_hourly.csv.gz` | SMARD (Bundesnetzagentur): day-ahead prices DE-LU + BE, DK1, DK2, FR, NL, NO2, AT, PL (2 series), CH, CZ; load, residual load, load forecast; TSO wind/solar forecasts; actual generation by fuel (lignite, hard coal, gas, nuclear, wind on/offshore, solar, biomass, hydro, pumped storage, other) | hourly, `timestamp_utc` | EUR/MWh; MW (= MWh per hour) | 1 Oct 2018 – today | prices: up to D-1; load forecast: D; actual generation/load: up to D-2; TSO wind/solar forecasts: published after the auction (reference only) |
| `gfs_dayD_full_20180930-20261127.csv.gz` | NOAA GFS weather forecasts, 00 UTC run of D-1: temperature, 10 m wind (u, v, speed, speed³), radiation, cloud, precipitation, snow proxies; 6 German zones, 2 offshore areas, 7 neighbours | hourly, long format: 1 row = `valid_utc` × `region` | °C, m/s, W/m², %, mm | delivery days 1 Oct 2018 – 28 Nov 2026 | D (forecast issued before the auction). Radiation/precipitation already aligned to the price hour |
| `capacity_monthly.csv` | Installed capacity DE: wind onshore, wind offshore, solar AC and DC, biomass, battery power and energy (energy-charts, Fraunhofer ISE) | monthly, `month` | GW (GWh for battery energy) | 2002 – Dec 2026 | previous month |
| `capacity_yearly.csv` | Installed capacity by type (nuclear, lignite, hard coal, gas, oil, hydro, pumped storage, biomass, wind, solar) for DE, FR, NL, BE, AT, PL, CZ, DK | yearly, `year` | GW | DE 2002–2026, DK 2014–2026, others 2014–2025 | previous year |
| `exchanges_hourly.csv.gz` | Commercial cross-border exchanges of DE with 11 neighbours + sum | hourly, `timestamp_utc` | GW, + = import into DE | Oct 2018 – today | up to D-2 (outcome of the same auction) |
| `ttf_daily.csv` | Gas: Dutch TTF front-month future (Yahoo `TTF=F`), OHLC, volume, `zero_volume` flag | daily, `date` | EUR/MWh | Jan 2018 – today | D-2 |
| `coal_monthly.csv` | Coal Australia and South Africa, EU natural gas (World Bank Pink Sheet) | monthly, `month` | USD/t, USD/MMBtu | Jan 2017 – Nov 2026 | previous month |
| `eua_daily.csv`, `eua_auctions.csv` | CO₂: EEX EU allowance primary auctions (daily summary and every auction) | auction days, `date` | EUR/t | 2018 – today | last auction at or before D-2 |
| `calendar_daily.csv` | Weekday, weekend, national holiday + population-weighted share, bridge days, Christmas period, hours in day (DST), 15-min market regime | daily, `day` | – | Oct 2018 – Dec 2026 | known in advance |
| `coverage_report.txt`, `quality_report.txt` | Rows, period, gaps per column; OK/INFO/WARN checks (`retrieve.py report quality`) | – | – | – | – |

**Planned for data v2 (ENTSO-E token pending):** `entsoe_forecasts_hourly` (day-ahead load and wind/solar
forecasts DE + 10 neighbours), `entsoe_unavailability` (plant outages DE, FR, with publication time),
`entsoe_fr_nuclear` (actual French nuclear generation).

## Network B: which of the candidate inputs exist

| Candidate input | Available? | Where |
|---|---|---|
| German and foreign electricity prices | ✅ | `smard_hourly` (`price_*`) |
| Gas, CO₂, coal prices | ✅ | `ttf_daily`, `eua_daily`, `coal_monthly` |
| German conventional generation capacity | ✅ yearly only | `capacity_yearly` (`cap_de_*`) |
| Foreign wind and solar installed capacity | ✅ yearly, to 2025 (DK 2026) | `capacity_yearly` (`cap_<country>_wind_*`, `_solar_*`) |
| Weather forecasts for neighbouring countries | ✅ | GFS file, regions `NB_*` |
| Foreign electricity demand forecasts | ⏳ v2 | `entsoe_forecasts_hourly` |
| French nuclear generation | ⏳ v2 | `entsoe_fr_nuclear` |
| Cross-border commercial exchanges | ✅ (lagged only) | `exchanges_hourly` |
| Generation unavailability | ⏳ v2 | `entsoe_unavailability` |
| Transmission capacity | ❌ not retrieved | – |
| Calendar | ✅ | `calendar_daily` |

## Validation of data v1 (for network A)

Checks on 3 Dec 2026 (details in `DATA/interim/quality_report.txt`):

- **Coverage:** all 70,873 hours of 1 Oct 2018 – 31 Oct 2026 (local) are in SMARD and in the model table;
  23- and 25-hour DST days are complete. No duplicate hours.
- **Targets:** wind onshore, wind offshore and solar generation have **no missing hour**.
- **Units:** generation in MW, capacity in GW → converted (× 1000) before computing capacity factors.
- **Capacity factors** (previous month's capacity, solar = AC): max 0.80 (onshore), 0.92 (offshore),
  0.70 (solar); **none above 1**. Mean factors drift down over time (offshore 0.40 in 2019 → 0.31 in Jan–Oct 2026),
  probably curtailment; a modelling caveat, not a data error.
- **Timing:** GFS radiation and SMARD solar generation correlate best with **no shift**
  (0.975 in the model table, 0.93–0.94 with ±1 h); June peak at 11–12 UTC for both. No shift needed
  (`HOUR_ENDING = []`).
- **Dropped days (network A):** 8 of 2,953 — 2022-04-21 (no GFS run) and 2022-08-27, 08-29, 09-03,
  09-09, 09-11, 09-16, 09-19 (one GFS forecast hour missing). Load-forecast gaps (1,036 h on 67 days,
  mostly Oct–Dec 2018) drop **no** day, because network A does not use the load forecast.
- **Known limitation:** energy-charts capacity is today's (revised) estimate of past months, not the value
  known at the time; the one-month lag reduces but does not remove this.
- **Model run:** `CODE/train_block_a.py` on data v1 runs to the end of validation (baselines, TCN training,
  sanity checks, Optuna with 3 trials, seeds, ablation) in about 4 minutes on a laptop CPU. Validation MAE
  (capacity-factor points, average 2022–2024): seasonal mean 0.110, Ridge 0.049, TCN 0.045 (tuned 0.044).
  The final refit / test cells (2025–2026) were deliberately **not** run: the test period is evaluated once, at the end.
- **Tested setups:** run as a script and cell by cell (working directory = repository root or `CODE/`);
  pandas 3.0 and pandas 2.2 give identical tables (70,681 hours, 2,945 days, 63 inputs).
