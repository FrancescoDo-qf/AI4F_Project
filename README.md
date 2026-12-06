# Forecasting German Day-Ahead Electricity Prices with a Two-Stage Merit-Order Network

Forecasts of the 24 hourly day-ahead electricity prices of the German–Luxembourg bidding zone (DE-LU)
for the next day, using only information available before the auction closes (12:00 CET on the day
before delivery). The model follows the merit order: Network A turns weather forecasts into wind and
solar output; subtracted from the TSO load forecast, this gives the residual load, from which Network B
reads the price of every hour on a supply curve that rises with the residual load. Both networks are
trained together.

## Repository

| Path | Content |
|---|---|
| `CODE/retrieve.py`, `CODE/retrieval/` | Download of every data source and conversion into tidy tables |
| `CODE/build_dataset.py` | Joins the tables into one model table, each input lagged to the time it is known |
| `CODE/training_model.py` | Model, benchmarks, tuning, test evaluation and diagnostics |
| `CODE/report/` | Scripts behind the report's tables and figures that `training_model.py` does not print (see [Reproducing the report](#reproducing-the-report)) |
| `DATA/` | Data, not stored in the repository (see [Data](#data)) |
| `.env.example` | Template for the API keys needed to download the data |
| `requirements.txt` | Python packages and versions |

## Installation

Python 3.12. The code runs on a CPU; no GPU is needed.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data

The data files are not stored in the repository. The model reads one file,
`DATA/processed/dataset_hourly.csv.gz`. There are two ways to get it.

### Option 1: shared data (recommended; no accounts or API keys needed)

The downloaded and processed data are shared as **data v2** (`AI4F_data_v2.zip`, 170 MB, HSG account needed):
https://universitaetstgallen-my.sharepoint.com/:f:/g/personal/josehector_talaverabejar_student_unisg_ch/IgAi1_k1ffKeQJHfLGJLYa6GAUCXouaF9eyiGP23_E6YfQU?e=ghLQjS

1. Download and unzip `AI4F_data_v2.zip`. It contains the folders `interim` and `processed` and
   `README_DATA.txt` (on Windows, "Extract All" may put them inside an extra folder `AI4F_data_v2`).
2. Move both folders into `DATA/` of this repository, so that the model table is at
   `DATA/processed/dataset_hourly.csv.gz`.
3. Run the model (see [Running the model](#running-the-model)). Nothing else needs to be downloaded or built.

`DATA/processed/` is all the model needs; `DATA/interim/` holds the per-source tables it was built from
(only needed to re-run `build_dataset.py`).

### Option 2: download from the sources

The data are downloaded from the sources and joined into the model table. Downloading requires an
ENTSO-E API token and a Google Earth Engine project.

```bash
cp .env.example .env               # fill in ENTSOE_API_TOKEN and GEE_PROJECT
earthengine authenticate           # once; opens the browser
python CODE/retrieve.py --list     # available sources
python CODE/retrieve.py            # all default sources (resumes) + coverage and quality reports
python CODE/retrieve.py gfs        # GFS weather forecasts (slowest step, up to about an hour)
python CODE/retrieve.py quality    # only re-run the data-quality checks
python CODE/build_dataset.py       # model tables in DATA/processed/ (under a minute)
```

`GEE_PROJECT` is the **project ID** of a Google Cloud project registered for Earth Engine
(https://code.earthengine.google.com/register, free for non-commercial use), not an API key.
ENTSO-E is slow and sometimes drops connections: re-running resumes from the cached years.

| Folder | Content |
|---|---|
| `DATA/raw/` | Files exactly as downloaded, never edited |
| `DATA/interim/` | One tidy table per source: hourly tables indexed by `timestamp_utc` (hour start, UTC), daily and monthly tables by date; nothing filled |
| `DATA/interim/coverage_report.txt` | Rows, period, missing values and longest gap per column |
| `DATA/interim/quality_report.txt` | OK / INFO / WARN per check over 1 Oct 2018 – 31 Oct 2026: gaps, frozen values, physical ranges, identities, timing of the GFS runs |
| `DATA/processed/` | Model tables written by `build_dataset.py` |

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

Each source's terms of use apply; credit the providers when reusing the data.

The delay at which each input is known before the auction is set in `CODE/retrieval/config.py`
(`AVAILABILITY`). `build_dataset.py` applies these delays and stops if an input would be more recent than
allowed. Known data issues are documented at the top of each module and checked by `quality.py`.

### Model tables (`DATA/processed/`)

| File | Content |
|---|---|
| `dataset_hourly.csv.gz` | One row per delivery hour (1 Oct 2018 – 31 Oct 2026): target price, every input with its delay applied, Network A targets, benchmark-only columns, flags `ok_A` / `ok_B` (day complete for that network) |
| `dataset_columns.csv` | Group, source and timing rule of every column |
| `build_report.txt` | What was filled, corrected and dropped; days kept per network |
| `block_a_targets.csv.gz` | Network A targets only: hourly generation and previous-month capacity (MW), onshore wind, offshore wind, solar |

`training_model.py` does not use the `ok_A` / `ok_B` flags; it applies its own completeness rule
(see [Running the model](#running-the-model)) and prints the days it keeps per year.

## Running the model

The model reads `DATA/processed/dataset_hourly.csv.gz` (see [Data](#data)). Run
`CODE/training_model.py` cell by cell (`# %%` cells, e.g. in VS Code or Jupyter), with the repository or
`CODE/` as working directory. It also runs as a script (`python CODE/training_model.py`); each plot
window then pauses the run until it is closed.

| Sections | What they do |
|---|---|
| Settings, 1–3 | Load the model table; keep the days on which every input, the target and the past prices used are complete (the same days for all models); cut them into daily sequences |
| 4 | Network A, Network B and the combined model (`C` in the code), with checks before training |
| 6 | Joint loss, training with early stopping, sanity checks |
| 8 | Validation years: number of epochs chosen on the previous year, then refits (see Evaluation) |
| 9 | Benchmarks |
| 10 | Hyperparameter tuning (Optuna) and a check over three random seeds (the tuning seed's result is reused, the other two are recomputed) |
| 12–14 | Refits over the test period, **test evaluation**, comparison with the benchmarks, diagnostics (forecasts with observed wind and solar, Network A vs the TSO forecast, learned supply curves) |

Sections 12–14 use the test period: run them once, with the final settings.

The default settings (`REFIT_MONTHS = 1`, `N_TRIALS = 12`) are those of the reported results. A full run
takes about 3 hours on a laptop CPU: about 2 hours for the 12 tuning trials, then the monthly refits of the
model and the benchmarks. With `N_TRIALS = 1` (default configuration only) it takes about 1–1.5 hours.

**Evaluation.** Every forecast uses only data from before the period it forecasts. For each validation
year *y* = 2022, 2023, 2024:

1. Number of epochs: a model trained on all days before year *y*−1 is early-stopped on year *y*−1, so the
   year being scored never chooses a checkpoint.
2. Refits: the year is cut into blocks of `REFIT_MONTHS` months; each block is forecast by a new model,
   trained from scratch on all days before the block for that number of epochs.

The test period, 1 January 2025 – 31 October 2026, follows the same rule, with 2024 choosing the number
of epochs. Inputs, supply-curve knots and loss scales use statistics of each training set only. Metrics:
mean absolute error (MAE) in EUR/MWh and MAE relative to the naive benchmark; all models are scored on
exactly the same hours. The learning curves shown in section 8 are those of the fit that chooses the
number of epochs.

**Benchmarks.** Naive forecast (same hour of the previous day from Tuesday to Friday, of the previous
week on Monday, Saturday and Sunday); an adapted LEAR (one lasso regression per hour on past price
profiles, the load forecast, wind and solar indicators, fuel and CO₂ prices and the calendar); a generic
TCN with the same inputs as the model but no supply curve; and the model trained without the wind and
solar term of the loss. All benchmarks follow the same refit schedule and epoch rule as the model, on
the validation years and the test period.

**Main settings** (top of the script):

| Setting | Controls |
|---|---|
| `START`, `END` | Delivery days used (`END` excluded) |
| `VAL_YEARS`, `TEST_START` | Validation years and start of the test period |
| `USE_PRICE_LAGS` | Whether Network B also receives the prices of the same hour on D-1, D-2, D-3 and D-7 |
| `LEVEL` | Level of the supply curve: `"skip"` = training mean + a learned linear term of the Network B inputs (default), `"anchor"` = previous day's average price, `"mean"` = training mean |
| `REFIT_MONTHS` | Refit frequency in months: 1 (default, used for the reported results), 2, 3 or 12 (yearly), for the model and all benchmarks |
| `N_TRIALS` | Number of Optuna trials (12 = the reported results): trial 0 is the default configuration (dropout 0.1, 32 channels, 32 units, learning rate 1e-3, λ = 1), the others are chosen by the TPE sampler; the best on the validation years is used for everything after section 10. Selected with 12 trials: learning rate 0.0015, λ = 0.43, architecture unchanged (relative MAE 0.504 with seed 123, 0.520 ± 0.016 over three seeds, against 0.521 and 0.527 ± 0.012 for the default). 1 evaluates only the default configuration |
| `SEED` | Random seed |

**Output:** tables of errors for the validation years and the test period, plots, and the trained model
in `DATA/network_C.pt` (the first refit of the test period, trained on all days before 2025).

## Reproducing the report

`training_model.py` prints the main comparison (validation and test), the check over three seeds, the forecasts
with observed wind and solar and Network A against the TSO forecast. Its validation table shows our model for
seed 123; the report's Table 4 gives the mean of the three seeds, which the script prints as one relative MAE.

The other numbers and figures of the report come from the scripts in `CODE/report/`. They load
`training_model.py` unchanged and use its functions, data and default settings, with the configuration
selected by the hyperparameter search (`RESULTS/tuning.json`, written by `tuning.py`):

| Script | Produces |
|---|---|
| `validation.py <job> <months>` | Validation 2022–2024 for one model and refit frequency: our model with seeds 123, 1, 2 (`c`, `c_s1`, `c_s2`), generic TCN (`gen`), generic TCN with the linear price level (`gen_skip`), our model without the capacity-factor loss (`lam0`), LEAR (`lear`); learning curves of the refit models (`curves`) |
| `test.py <job> <months>` | Test period for one model (`c`, `gen`, `lam0`, `simple` = naive and LEAR), with the hourly forecasts |
| `supply_curves.py` | Learned supply curves of the first test refit (data of Figure 10) |
| `results.py` | Tables and numbers of Sections 4 and 5 (Tables 2, 4 and 5: refit frequency, validation, test, RMSE, Diebold–Mariano tests, Module A and oracle, errors by year, month and hour) and Figures 5, 10 and 11 |
| `background.py` | Figure 2 (the report shows its lower panel) and the numbers of Sections 1, 2 and 5.6 |
| `tuning.py [n_trials]` | Hyperparameter search on the validation years (12 trials by default, as in `training_model.py`, then the selected configuration with three seeds); stops before the test. Writes `RESULTS/tuning.json` (selected configuration) and `RESULTS/tuning_trials.csv`. About 2–2.5 hours |
| `run_all.py [--parallel N]` | All of the above in the right order: first `tuning.py` (skipped if `RESULTS/tuning.json` exists), then the others (about 1 hour with `--parallel 4`) |

```bash
python CODE/report/run_all.py --parallel 4
```

Outputs go to `RESULTS/` (not in git): result records, hourly forecasts, `RESULTS/figures/` and one log per job
in `RESULTS/logs/`; `RESULTS/logs/results.log` holds the printed numbers. The test period is evaluated with the
settings fixed on the validation years.

