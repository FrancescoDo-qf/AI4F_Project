# %%
#_________________ BLOCK A – DATA: FROM CSV FILES TO X AND Y __________________
from pathlib import Path

import numpy as np
import pandas as pd

# Data: the tables in DATA/interim of this repository (download "data v1", see README).
# Repository root = folder above CODE/. In interactive # %% cells __file__ may not
# exist: then the working directory is used (CODE/ or the repository root).
try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:
    ROOT = Path.cwd().parent if Path.cwd().name == "CODE" else Path.cwd()
DATA_DIR = ROOT / "DATA" / "interim"
GFS_FILE = DATA_DIR / "gfs_dayD_full_20180930-20261127.csv.gz"   # weather forecasts (retrieval/gfs.py)
SMARD_FILE = DATA_DIR / "smard_hourly.csv.gz"                   # actual generation, load forecast (MW)
CAPACITY_FILE = DATA_DIR / "capacity_monthly.csv"               # installed capacity (GW, monthly)
# (The synthetic test files of generate_synthetic_a.py are no longer read: Section 1
# builds the same `targets` table from the real SMARD and capacity files.)

REGIONS = ["DE_CE", "DE_CW", "DE_NE", "DE_NW", "DE_SE", 
           "DE_SW", "OFF_BALTIC", "OFF_NORTHSEA"]
WEATHER = ["temp_c", "u10", "v10", "ws10", "ws10_cubed", 
           "radiation_wm2", "cloud_pct"]
# Variables stamped at the end of their averaging hour (raw GFS radiation).
# Empty: synthetic data and the cleaned real files are already aligned
# with the delivery hour, so no shift is needed here.
HOUR_ENDING = []
TECH = ["onshore", "offshore", "pv"]

START, END = "2018-10-01", "2026-11-01"              # project period (END excluded)
VAL_YEARS = [2022, 2023, 2024]                       # expanding windows: train up to year-1, validate on year
TEST_START = "2025-01-01"                            # test = Jan 2025 -> Oct 2026, used once at the end
MAX_HOURS = 25                                       # longest local day (October DST change)


# %%
#_________________________________1. IMPORT DATA_________________________________
# Weather data
gfs = pd.read_csv(GFS_FILE, parse_dates=["valid_utc"])
gfs = gfs[gfs["region"].isin(REGIONS)]

weather = gfs.pivot_table(index="valid_utc", columns="region", values=WEATHER)
weather.columns = [f"{var}_{region}" for var, region in weather.columns]

# Hour-ending variables: for the hour [h, h+1) use the value stamped h+1
shifted = [c for c in weather.columns if c.startswith(tuple(HOUR_ENDING))]
weather[shifted] = weather[shifted].shift(-1, freq="h")

# Target data: actual generation (SMARD, MW per hour) and installed capacity
# (energy-charts, GW per month), in the same layout as the synthetic targets file.
# Each hour gets the capacity of the PREVIOUS month (German local time): it is
# known at the auction, the current month's value is not (no look-ahead).
smard = pd.read_csv(SMARD_FILE, parse_dates=["timestamp_utc"], index_col="timestamp_utc")
targets = pd.DataFrame({"gen_onshore_mw": smard["gen_wind_onshore"],
                        "gen_offshore_mw": smard["gen_wind_offshore"],
                        "gen_pv_mw": smard["gen_solar"],
                        # not used by network A (later: residual load); its gaps drop no day
                        "load_forecast_mw": smard["load_forecast"]})
targets.index.name = "valid_utc"

cap = pd.read_csv(CAPACITY_FILE, parse_dates=["month"], index_col="month")
month = targets.index.tz_convert("Europe/Berlin").tz_localize(None).to_period("M").to_timestamp()
prev_month = month - pd.DateOffset(months=1)
for k, col in {"onshore": "cap_wind_onshore", "offshore": "cap_wind_offshore",
               "pv": "cap_solar_ac"}.items():
    targets[f"cap_{k}_mw"] = cap[col].reindex(prev_month).to_numpy() * 1000   # GW -> MW

Y = pd.DataFrame({f"cf_{k}": targets[f"gen_{k}_mw"] / targets[f"cap_{k}_mw"] for k in TECH})
capacity = targets[[f"cap_{k}_mw" for k in TECH]] / 1000
capacity.columns = [f"cap_{k}_gw" for k in TECH]

X = weather.join(capacity)

# Calendar on a circle (23:00 is next to 00:00, 31 Dec next to 1 Jan)
local = X.index.tz_convert("Europe/Berlin")
X["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
X["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
X["doy_sin"] = np.sin(2 * np.pi * local.dayofyear / 365.25)
X["doy_cos"] = np.cos(2 * np.pi * local.dayofyear / 365.25)

x_cols, y_cols = list(X.columns), list(Y.columns)


# %%
#______________2. ONE TABLE, PROJECT PERIOD, COMPLETE DAYS ONLY______________
df = X.join(Y, how="inner")

all_hours = pd.date_range(START, END, freq="h", 
                          inclusive="left", 
                          tz="Europe/Berlin").tz_convert("UTC")
df = df[df.index.isin(all_hours)].copy()
df["day"] = df.index.tz_convert("Europe/Berlin").tz_localize(None).normalize()

# A day is dropped if one of its hours is missing or has a missing value
missing = all_hours.difference(df.index)
bad_days = set(missing.tz_convert("Europe/Berlin").tz_localize(None).normalize())
bad_days |= set(df.loc[df[x_cols + y_cols].isna().any(axis=1), "day"])
df = df[~df["day"].isin(bad_days)].sort_index()

print(f"Missing hours: {len(missing)} | days dropped: {len(bad_days)}")
print("Dropped days:", sorted(d.strftime("%Y-%m-%d") for d in bad_days))
print(f"Capacity factors outside [0, 1]: {int(((df[y_cols] < 0) | (df[y_cols] > 1)).sum().sum())}")


# %%
#________________________3. DAILY SEQUENCES AND MASK_________________________
# Turn an hourly table into one sequence per local day, padded to 25 hours.
# The mask is 1 for real hours and 0 for padding, so the loss can ignore padded hours.
def to_daily(part, x_cols, y_cols):
    days = part["day"].unique()
    pos = part.groupby("day").cumcount().to_numpy()        # position of each hour within its day
    row = np.searchsorted(days, part["day"].to_numpy())     # index of the day of each hour

    X = np.zeros((len(days), MAX_HOURS, len(x_cols)), dtype="float32")
    Y = np.zeros((len(days), MAX_HOURS, len(y_cols)), dtype="float32")
    mask = np.zeros((len(days), MAX_HOURS), dtype="float32")

    X[row, pos] = part[x_cols].to_numpy("float32")
    Y[row, pos] = part[y_cols].to_numpy("float32")
    mask[row, pos] = 1.0
    # Conv1d wants (days, variables, hours)
    return X.transpose(0, 2, 1), Y.transpose(0, 2, 1), mask


# %%
#________________________4. WINDOWS AND NORMALISATION________________________
# Expanding window for one validation year: train on all days before the year,
# validate on the year. Inputs are normalised with the training part only.
def make_window(df, year, x_cols):
    # Split dates
    train = df[df["day"] < f"{year}-01-01"].copy()
    val = df[df["day"].dt.year == year].copy()

    # Mean and std from the training part, applied to both parts
    mean, std = train[x_cols].mean(), train[x_cols].std().replace(0, 1) # avoid division by zero
    train[x_cols] = (train[x_cols] - mean) / std
    val[x_cols] = (val[x_cols] - mean) / std
    return train, val

# Check the three validation windows
for year in VAL_YEARS:
    train, val = make_window(df, year, x_cols)
    print(f"window {year}: train {train['day'].nunique()} days | "
          f"val {val['day'].nunique()} days")


# %%
#____________________________BASELINE MODELS________________________________

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

### Seasonal mean
def seasonal_mean(train, val, y_cols):
    # Extract month and hour in German local time
    def month_hour(part):
        local = part.index.tz_convert("Europe/Berlin")
        return [local.month, local.hour]

    # Estimate historical capacity factors for each month-hour combination
    # using training observations only
    seasonal = train[y_cols].groupby(month_hour(train)).mean()

    # Assign the corresponding seasonal average to each validation hour
    keys = pd.MultiIndex.from_arrays(month_hour(val))
    return seasonal.reindex(keys).to_numpy()


# %%
### Baseline validation
# Logarithmic grid of Ridge regularisation parameters
alphas = np.logspace(-2, 4, 15)

# Store MAE by validation year and technology
# Ridge has an additional dimension for the regularisation parameter
seasonal_mae = np.zeros((len(VAL_YEARS), len(y_cols)))
ridge_mae = np.zeros((len(VAL_YEARS), len(alphas), len(y_cols)))

for i, year in enumerate(VAL_YEARS):
    # Split and normalise using training statistics only
    train, val = make_window(df, year, x_cols)

    X_train, Y_train = train[x_cols], train[y_cols]
    X_val, Y_val = val[x_cols], val[y_cols]

    # Seasonal mean predictions and MAE for each technology
    pred = seasonal_mean(train, val, y_cols)
    seasonal_mae[i] = mean_absolute_error(
        Y_val, pred, multioutput="raw_values")

    # Ridge regression: evaluate each alpha on the same validation window
    for j, alpha in enumerate(alphas):
        model = Ridge(alpha=alpha).fit(X_train, Y_train)
        pred = model.predict(X_val).clip(0, 1)
        ridge_mae[i, j] = mean_absolute_error(
            Y_val, pred, multioutput="raw_values")


# %%
### Optimal alpha selection
# Average MAE across validation years and technologies for each alpha
alpha_mae = ridge_mae.mean(axis=(0, 2))

# Select the alpha that minimises average validation MAE
best_idx = np.argmin(alpha_mae)
best_alpha = alphas[best_idx]

print(f"Optimal alpha: {best_alpha:.4g}")

# Check whether the search range should be extended
if best_idx in (0, len(alphas) - 1):
    print("Warning: optimal alpha at the boundary of the grid.")


# %%
### Baseline comparison
# Collect validation results for each model
results = {"Seasonal mean": seasonal_mae,
           "Ridge": ridge_mae[:, best_idx]}

# Report MAE by validation year and technology
for name, mae in results.items():
    print(f"\n{name}:")
    print(pd.DataFrame(mae, index=VAL_YEARS, columns=y_cols).round(5))

# Compare average performance across validation windows
comparison = pd.DataFrame(
    {name: mae.mean(axis=0) for name, mae in results.items()},
    index=y_cols)

# Overall MAE with equal weight assigned to each technology
comparison.loc["Overall MAE"] = comparison.mean()

print("\nBaseline comparison:")
print(comparison.round(5))



# %%
'''
NETWORK A: TCN
Temporal convolutional network: maps the weather forecast of day D to the
hourly capacity factors of onshore wind, offshore wind and solar.
Each hour also sees the forecast of the neighbouring hours, so the network
can use the shape of the day (e.g. a front arriving) and not only one hour.
'''

import random
import time
import copy

import torch
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn
import matplotlib.pyplot as plt

### Setup and seed
# Use the GPU if there is one (for our data size the CPU should be enough
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED, BATCH_SIZE = 123, 32          # days per batch, about 770 hourly targets

# Define function set_seed for every source of randomness (py, np, torch)
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed) 
    torch.manual_seed(seed)

### From DataFrames to tensors
# Define function make_tensors: for one validation year, split and normalise (make_window), 
# build the daily sequences (to_daily) and turn them into PyTorch tensors.
# Training days go into a DataLoader that serves shuffled mini-batches;
# the validation year stays as whole tensors, evaluated in one pass.
def make_tensors(df, year, x_cols, y_cols, batch_size, seed):
    # Call function to split and normalise with training statistics only
    train, val = make_window(df, year, x_cols)
    # Daily sequences: X (days, 63, 25), Y (days, 3, 25), mask (days, 25)
    X_train, Y_train, m_train = to_daily(train, x_cols, y_cols)
    X_val, Y_val, m_val = to_daily(val, x_cols, y_cols)

    # Convert NumPy -> PyTorch
    train_set = TensorDataset(torch.tensor(X_train),torch.tensor(Y_train),
                              torch.tensor(m_train))
    val_data = (torch.tensor(X_val), torch.tensor(Y_val),torch.tensor(m_val))

    # Shuffle whole days, only inside the training period. The shuffle
    # has its own generator (the batch order depends only on the seed)
    loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    return loader, val_data


# %%
# Block to check the tensors creation on one window (validation 2024)
year = 2024
loader, (X_val, Y_val, m_val) = make_tensors(df, year, x_cols, y_cols,BATCH_SIZE, SEED)

# Shapes: (days, variables, hours) for X and Y, (days, hours) for the mask
X_b, Y_b, m_b = next(iter(loader))
print(f"One batch:  X {tuple(X_b.shape)} | Y {tuple(Y_b.shape)} | "
      f"mask {tuple(m_b.shape)}")
print(f"Validation: X {tuple(X_val.shape)} | Y {tuple(Y_val.shape)} | "
      f"mask {tuple(m_val.shape)}")

# The mask must count exactly the hourly rows of the year (same hours
# as the baselines) and days must have 23, 24 or 25 hours
val_rows = df["day"].dt.year == year
print(f"Real hours: mask {int(m_val.sum())} | table {val_rows.sum()}")
print(f"Hours per day: {sorted(set(m_val.sum(dim=1).int().tolist()))}")

# Padding must be exactly zero (zero input = training mean)
pad = m_val == 0
print(f"Largest |X| on padding: "
      f"{X_val.transpose(1, 2)[pad].abs().max():.2f}")

# Same targets as the hourly table: sums per technology must match
y_table = df.loc[val_rows, y_cols].to_numpy().sum(axis=0)
print("Target sums, tensor:", Y_val.sum(dim=(0, 2)).numpy().round(1))
print("Target sums, table: ", y_table.round(1))


# %%
#__________________________ MODEL SPECIFICATION ______________________________

# Two convolutional layers combine each hour with its neighbours (a 7-hour window); 
# the last layer gives the three capacity factors, between 0 and 1. The kernel size determines 
# the concolutional window (kernel_size = 1 corresponds to a MLP)
class TCN(nn.Module):
    def __init__(self, n_inputs, n_outputs, channels=32, kernel_size=3,
                 dilations=(1, 2), dropout=0.0):
        super().__init__()

        # One convolutional layer per dilation; padding="same" keeps
        # 25 hours in and 25 hours out
        self.hidden = nn.ModuleList()
        n_in = n_inputs
        for d in dilations:
            self.hidden.append(nn.Conv1d(n_in, channels, kernel_size,
                                         dilation=d, padding="same"))
            n_in = channels
        self.dropout = nn.Dropout(dropout)

        # Output layer: for each hour, from the hidden channels to the
        # three capacity factors (kernel 1, no mixing across hours)
        self.output = nn.Conv1d(channels, n_outputs, kernel_size=1)

    def forward(self, x, mask):
        # mask (days, 25) -> (days, 1, 25), to multiply every channel
        m = mask.unsqueeze(1)
        # Padded hours are set to zero in the input and after each hidden
        # layer, so they never enter the computation of the real hours
        x = x * m
        for conv in self.hidden:
            x = torch.relu(conv(x)) * m
            x = self.dropout(x)
        return torch.sigmoid(self.output(x))


### Loss and validation metric
# Written by hand instead of torch's nn.L1Loss, which would also count the
# padded hours: here errors are averaged over real hours only, and the
# yearly MAE per technology pools hours like the baselines' metric
def masked_mae(pred, y, mask):
    m = mask.unsqueeze(1)
    error = (pred - y).abs() * m
    # Divide by the number of real values: real hours x 3 technologies
    return error.sum() / (m.sum() * y.shape[1])

def mae_by_tech(pred, y, mask):
    m = mask.unsqueeze(1)
    error = ((pred - y).abs() * m).sum(dim=(0, 2))    # one sum per tech
    return (error / mask.sum()).detach().cpu().numpy()  


# Sanity checks over the network structure before training
torch.manual_seed(SEED)
model = TCN(len(x_cols), len(y_cols))
n_params = sum(p.numel() for p in model.parameters())
print(f"Parameters: {n_params}")
with torch.no_grad():
    pred = model(X_val, m_val)

# Output: same shape as the targets, values strictly between 0 and 1
print(f"Output shape: {tuple(pred.shape)} | "
      f"range: {pred.min():.3f} to {pred.max():.3f}")
# Initial loss: outputs are close to 0.5, so the loss should be close to
# the error of predicting 0.5 everywhere
loss_05 = masked_mae(torch.full_like(Y_val, 0.5), Y_val, m_val)
print(f"Initial loss: {masked_mae(pred, Y_val, m_val):.4f} | "
      f"predicting 0.5: {loss_05:.4f}")

# Padding must not affect real hours: put noise on the padded hours
# of the input and check that predictions on real hours do not move
noise = torch.randn_like(X_val) * (1 - m_val).unsqueeze(1)
with torch.no_grad():
    pred_noise = model(X_val + noise, m_val)
change = ((pred_noise - pred).abs() * m_val.unsqueeze(1)).max()
print(f"Largest change on real hours: {change:.1e}")
# Per-technology MAE: their average equals the loss on the whole year
print("MAE by technology:", mae_by_tech(pred, Y_val, m_val).round(4))


# %%
#______________________ TRAINING AND SANITY CHECKS ___________________________

### Training with early stopping
# Weights are updated batch by batch; after each epoch the validation year decides 
# which weights to keep and when to stop (to prevent overfitting)
def train_model(model, loader, val_data, lr=1e-3, weight_decay=0.0,
                max_epochs=200, patience=12):
    X_val, Y_val, m_val = val_data

    # AdamW = Adam with correct weight decay (identical if it is 0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=weight_decay)
    
    # Track the training and validation loss
    history = {"train": [], "val": []}
    best_loss, best_epoch = float("inf"), 0

    for epoch in range(1, max_epochs + 1):
        model.train()                       # dropout on
        batch_losses = []
        for X_b, Y_b, m_b in loader:
            optimizer.zero_grad()           # gradients add up: reset
            loss = masked_mae(model(X_b, m_b), Y_b, m_b)
            # backpropagation
            loss.backward()                 
            # update the weights
            optimizer.step()                
            batch_losses.append(loss.item())
        model.eval()                        
        with torch.no_grad():
            val_loss = masked_mae(model(X_val, m_val), Y_val, m_val).item()
        history["train"].append(np.mean(batch_losses))
        history["val"].append(val_loss)

        # Keep a copy of the best weights; stop after `patience` epochs
        # without improvement
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_weights = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break
    # Consider the best epoch 
    model.load_state_dict(best_weights)     
    return model, history, best_epoch

# Training and validation curves (best epoch marked)
def plot_history(history, best_epoch, title=""):
    epochs = range(1, len(history["train"]) + 1)
    plt.figure(figsize=(7, 4))
    plt.plot(epochs, history["train"], label="Training loss")
    plt.plot(epochs, history["val"], label="Validation loss")
    plt.axvline(best_epoch, color="gray", linestyle="--",
                label=f"Best epoch ({best_epoch})")
    plt.xlabel("Epoch")
    plt.ylabel("Masked MAE")
    plt.yscale("log")       # used to show small improvement in case it is needed
    plt.title(title)
    plt.legend()
    plt.show()


### Validation on the three windows
# Expanding windows as for the baselines: train up to year-1, validate on year (2022-2024), 
# then average. To test a variant, pass only the setting that changes: model_args 
# for the network (e.g. more channels), train_args for the training (e.g. a smaller learning rate).
def run_windows(df, x_cols, y_cols, model_args={}, train_args={},
                batch_size=BATCH_SIZE, seed=SEED, plot=True):
    mae = np.zeros((len(VAL_YEARS), len(y_cols)))
    best_epochs = []

    for i, year in enumerate(VAL_YEARS):
        loader, (X_val, Y_val, m_val) = make_tensors(
            df, year, x_cols, y_cols, batch_size, seed)

        # New network for each window, same initial weights
        torch.manual_seed(seed)
        model = TCN(len(x_cols), len(y_cols), **model_args)
        model, history, best_epoch = train_model(
            model, loader, (X_val, Y_val, m_val), **train_args)
        
        with torch.no_grad():
            mae[i] = mae_by_tech(model(X_val, m_val), Y_val, m_val)
        best_epochs.append(best_epoch)       # used later for the refit
        if plot:
            plot_history(history, best_epoch, title=f"Validation {year}")
    return mae, best_epochs


# %%
### First run: default network, compared with Ridge
start = time.perf_counter()
tcn_mae, tcn_epochs = run_windows(df, x_cols, y_cols)
print(f"Time: {time.perf_counter() - start:.0f} s")

print(pd.DataFrame(tcn_mae, index=VAL_YEARS, columns=y_cols).round(5))
print(f"Average MAE: TCN {tcn_mae.mean():.5f} | "
      f"Ridge {ridge_mae[:, best_idx].mean():.5f}")
print(f"Best epochs: {tcn_epochs}")


# %%
### SANITY CHECKS
# 1. Small-sample overfitting
# Train and evaluate on the same 8 days to check whether the
# network can memorise a small sample without regularisation.
loader, _ = make_tensors(df, 2024, x_cols, y_cols, BATCH_SIZE, SEED)
few = tuple(t[:8] for t in loader.dataset.tensors)
small_loader = DataLoader(TensorDataset(*few), batch_size=8)
set_seed(SEED)

model = TCN(len(x_cols), len(y_cols))
_, history, best_epoch = train_model(
    model, small_loader, few,
    max_epochs=2000, patience=2000)

print(f"Initial MAE:         {history['val'][0]:.5f}")
print(f"Small-sample MAE:    {min(history['val']):.5f}")
print(f"Full validation MAE: {tcn_mae.mean():.5f}")
plot_history(history, best_epoch, title="Small-sample overfitting")

# 2. Reproducibility
# Repeat a short training run with the same seed.
short = {"max_epochs": 5}
a, _ = run_windows(df, x_cols, y_cols, seed=SEED,
                   train_args=short, plot=False)
b, _ = run_windows(df, x_cols, y_cols, seed=SEED,
                   train_args=short, plot=False)

print("Reproducibility:", "OK" if np.array_equal(a, b) else "NOT OK")

# 3. Sensitivity to random seeds
# Assess the variability of validation performance across seeds.
seeds = [1, 2, 3]
seed_mae = np.array([
run_windows(df, x_cols, y_cols, seed=s, plot=False)[0].mean()
    for s in seeds])

print("Seeds:", seeds)
print("MAE by seed:", seed_mae.round(5))
print(f"Mean MAE: {seed_mae.mean():.5f}")
print(f"Std MAE:  {seed_mae.std(ddof=1):.5f}")



# %%
#______________________ TUNING AND FORECAST __________________________________
### Hyperparameter tuning
# Joint optimisation with Optuna rather than manual tuning to account for interactions 
# between hyperparameters. Configurations are evaluated by average val MAE across the usual windows.
import optuna

N_TRIALS = 3           # few (e.g. 3) on synthetic data, just to test
# Turn one set of hyperparameters into the arguments of TCN and
# train_model (used for every trial and for the final configuration)
def to_args(p):
    model_args = {"dilations": (1, 2)[:p["depth"]],
                  "channels": p["channels"], "dropout": p["dropout"]}
    train_args = {"lr": p["lr"], "weight_decay": p["weight_decay"]}
    return model_args, train_args

# Sample hyperparameters and evaluate them using run_windows, minimising the 
# average MAE across the three validation windows.
def objective(trial):
    p = {"lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
         "depth": trial.suggest_int("depth", 1, 2),
         "channels": trial.suggest_categorical("channels", [32, 64, 128]),
         "dropout": trial.suggest_categorical("dropout", [0.0, 0.1, 0.2]),
         "weight_decay": trial.suggest_categorical("weight_decay",
                                                   [0.0, 1e-2])}

    # The widest network is only tried with dropout (avoid ovefitting)
    if p["channels"] == 128 and p["dropout"] == 0:
        raise optuna.TrialPruned()
    mae, epochs = run_windows(df, x_cols, y_cols, *to_args(p), plot=False)
    trial.set_user_attr("best_epochs", epochs)       # for the refit
    trial.set_user_attr("mae_by_tech", mae.mean(axis=0).round(5).tolist())
    return mae.mean()

# Seeded sampler: the same trials are proposed at every run.
# The initial network is evaluated first, as a reference.
study = optuna.create_study(direction="minimize",
                            sampler=optuna.samplers.TPESampler(seed=SEED))
study.enqueue_trial({"lr": 1e-3, "depth": 2, "channels": 32,
                     "dropout": 0.0, "weight_decay": 0.0})
study.optimize(objective, n_trials=N_TRIALS)

# %%
# Results: all trials sorted by MAE, then the selected configuration
trials = study.trials_dataframe(attrs=("number", "value", "params",
                                       "user_attrs", "state"))
print(trials.sort_values("value").round(5).to_string(index=False))
# Selected configuration and its best epochs (needed for the final refit)
final_model, final_train = to_args(study.best_params)
final_epochs = study.best_trial.user_attrs["best_epochs"]
print(f"\nBest MAE {study.best_value:.5f} | {study.best_params} | "
      f"best epochs {final_epochs}")

# Best MAE found as the search goes on
optuna.visualization.matplotlib.plot_optimization_history(study)
plt.show()

# %%
# Robustness: the selected configuration with three seeds
# (curves plotted for the first one)
final_mae = [run_windows(df, x_cols, y_cols, final_model, final_train,
                         seed=s, plot=(s == SEED))[0].mean()
             for s in [SEED, 1, 2]]
print(f"Selected configuration: MAE {np.mean(final_mae):.5f} "
      f"± {np.std(final_mae, ddof=1):.5f} over 3 seeds")

# %%
# Optional Ablation: same configuration and seed without the time window
# The idea is to check if the temporal convolution is needed
# (kernel 1 = hourly MLP)
mlp_mae, _ = run_windows(df, x_cols, y_cols,
                         {**final_model, "kernel_size": 1}, final_train,
                         plot=False)
print(f"Seed {SEED}: TCN {final_mae[0]:.5f} | MLP {mlp_mae.mean():.5f}")


# %%
### Final refit
# Refit on the entire pre-test period using the selected hyperparameters
# and the median best epoch across validation windows.
train = df[df["day"] < TEST_START].copy()
test = df[df["day"] >= TEST_START].copy()
mean, std = train[x_cols].mean(), train[x_cols].std().replace(0, 1)
train[x_cols] = (train[x_cols] - mean) / std
test[x_cols] = (test[x_cols] - mean) / std

X_tr, Y_tr, m_tr = map(torch.tensor, to_daily(train, x_cols, y_cols))
X_te, Y_te, m_te = map(torch.tensor, to_daily(test, x_cols, y_cols))

set_seed(SEED)
loader = DataLoader(TensorDataset(X_tr, Y_tr, m_tr),
                    batch_size=BATCH_SIZE, shuffle=True,
                    generator=torch.Generator().manual_seed(SEED))

n_epochs = int(np.median(final_epochs))
final_net = TCN(len(x_cols), len(y_cols), **final_model)
optimizer = torch.optim.AdamW(final_net.parameters(), **final_train)

final_net.train()
for epoch in range(n_epochs):
    for X_b, Y_b, m_b in loader:
        optimizer.zero_grad()
        loss = masked_mae(final_net(X_b, m_b), Y_b, m_b)
        loss.backward()
        optimizer.step()
print(f"Refit: {n_epochs} epochs on {len(X_tr)} days")


# %%
### Test evaluation of the TCN and the baselines
final_net.eval()
with torch.no_grad():
    tcn_pred = final_net(X_te, m_te).transpose(1, 2)[m_te == 1].numpy()

# Refit the baselines on the same training period
ridge = Ridge(alpha=best_alpha).fit(train[x_cols], train[y_cols])
preds = {"Seasonal mean": seasonal_mean(train, test, y_cols),
        "Ridge": ridge.predict(test[x_cols]).clip(0, 1),
        "TCN": tcn_pred}

# Capacity factor MAE by technology
test_results = pd.DataFrame({
    name: mean_absolute_error(test[y_cols], p, multioutput="raw_values")
    for name, p in preds.items()}, index=y_cols)

test_results.loc["Overall MAE"] = test_results.mean()
print(test_results.round(5))

# MAE of aggregate renewable generation in MW
cap_mw = df.loc[test.index, [f"cap_{k}_gw" for k in TECH]].to_numpy() * 1000

for name, p in preds.items():
    error_mw = ((p - test[y_cols].to_numpy()) * cap_mw).sum(axis=1)
    print(f"{name}: {np.abs(error_mw).mean():,.0f} MW")
