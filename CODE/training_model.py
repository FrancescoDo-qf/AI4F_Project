# %%
#_________________________________ SETTINGS _________________________________
from pathlib import Path

import numpy as np
import pandas as pd

# Repository root: the first folder above this script that contains DATA
try:
    HERE = Path(__file__).resolve().parent
except NameError:                       # interactive window: no __file__
    HERE = Path.cwd()
ROOT = next(p for p in [HERE, *HERE.parents] if (p / "DATA").is_dir())
DATA_FILE = ROOT / "DATA" / "processed" / "dataset_hourly.csv.gz"

START, END = "2018-10-01", "2026-11-01"   # delivery days, END excluded
VAL_YEARS = [2022, 2023, 2024]            # expanding windows
TEST_START = "2025-01-01"                 # test: used once, at the end
MAX_HOURS = 25                            # longest local day (DST)
SEED, BATCH_SIZE = 123, 32                # batch = 32 days
KNOT_Q = [0.05, 0.25, 0.5, 0.75, 0.95]    # merit-order knots (quantiles)

### Column groups
REGIONS = ["DE_CE", "DE_CW", "DE_NE", "DE_NW", "DE_SE", "DE_SW",
           "OFF_BALTIC", "OFF_NORTHSEA"]
WEATHER = ["temp_c", "u10", "v10", "ws10", "ws10_cubed",
           "radiation_wm2", "cloud_pct"]
TECH = ["onshore", "offshore", "pv"]
CONV = ["nuclear", "lignite", "hard_coal", "gas", "oil", "hydro",
        "hydro_pumped_storage"]
NEIGHBOURS = ["AT", "BE", "CZ", "DK", "FR", "NL", "PL"]
CALENDAR = ["holiday_national", "holiday_share_pop", "bridge_day",
            "christmas_period"]

# Inputs of A: weather of D, installed capacity, time of day and year
A_COLS = ([f"{v}_{r}" for r in REGIONS for v in WEATHER]
          + [f"cap_{k}_gw" for k in TECH]
          + ["hour_sin", "hour_cos", "doy_sin", "doy_cos"])

B_COLS = (
    ["ttf_eur_mwh", "eua_eur_t", "coal_aus_usd_t", "coal_saf_usd_t"]
    + [f"cap_de_{t}_gw" for t in CONV]
    + ["fr_nuclear_d2_mw"]
    + [f"{x}_{c}" for c in NEIGHBOURS for x in ["wind_idx", "pv_idx", "temp"]]
    + CALENDAR
    + [f"wd_{d}" for d in range(7)]
    + ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]
)

# Optional autoregressive inputs: historical prices of the same local hour.
LAGS = [1, 2, 3, 7]
USE_PRICE_LAGS = True

if USE_PRICE_LAGS:
    B_COLS += [f"price_DE_LU_lag{k}" for k in LAGS]

# Physical quantities, never normalised: they build the residual load
PHYS_COLS = ["load_gw"] + [f"cap_{k}_phys" for k in TECH]
CF_COLS = [f"cf_{k}" for k in TECH]       # labels of A
PRICE = "price_DE_LU"                     # target of C


# %%
#______________________________ 1. IMPORT DATA ______________________________
df = pd.read_csv(DATA_FILE, parse_dates=["timestamp_utc", "day_D"],
                 index_col="timestamp_utc")

### Derived columns
# Built in a dict and joined at once: adding columns one by one to a wide table is slow (pandas PerformanceWarning)
new = {}
for k in TECH:
    new[f"cf_{k}"] = df[f"gen_{k}_mw"] / df[f"cap_{k}_mw"]
    new[f"cap_{k}_gw"] = df[f"cap_{k}_mw"] / 1000     # input of A
    new[f"cap_{k}_phys"] = new[f"cap_{k}_gw"]         # copy kept raw
new["load_gw"] = df["load_forecast_mw"] / 1000

# Calendar: hour and day of the year on a circle, weekday as dummies
new["hour_sin"] = np.sin(2 * np.pi * df["hour_local"] / 24)
new["hour_cos"] = np.cos(2 * np.pi * df["hour_local"] / 24)
new["doy_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
new["doy_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)
for d in range(7):
    new[f"wd_{d}"] = (df["weekday"] == d).astype(float)

# copy() stores the table compactly again (one block per data type)
df = pd.concat([df, pd.DataFrame(new)], axis=1).copy()
df[CALENDAR] = df[CALENDAR].astype(float)


# %%
#__________________ 2. PROJECT PERIOD, COMPLETE DAYS ONLY ___________________

### Daily price profiles

# Reshape hourly prices into daily profiles with 24 local hours.
# DST: average the repeated autumn hour and interpolate the missing spring hour.
prof = df.pivot_table(index="day_D", columns="hour_local", values=PRICE, aggfunc="mean")
prof = prof.reindex(columns=range(24)).interpolate(axis=1,
                                                   limit_area="inside")

# Invalidate incomplete price profiles to prevent interpolation from filling genuinely missing observations
counts = df.groupby("day_D").agg(n=(PRICE, "count"),
                                 expected=("hours_in_day", "first"))
full = counts["n"] == counts["expected"]
prof.loc[~full.reindex(prof.index, fill_value=False)] = np.nan

# Create a continuous daily index so that lagged profiles can be retrieved by calendar distance
prof = prof.reindex(pd.date_range(prof.index[0], prof.index[-1]))
P, day0 = prof.to_numpy(), prof.index[0]

# Identify days for which all four historical price profiles are available.
# Shifting the availability indicator by k days checks the profile of D-k.
ok = pd.Series(~np.isnan(P).any(axis=1), index=prof.index)
lags_ok = pd.Series(np.logical_and.reduce(
    [ok.shift(k, fill_value=False) for k in LAGS]), index=prof.index)

### Complete days
# Restrict the dataset to the project period and preserve chronological order.
df = df[(df["day_D"] >= START) & (df["day_D"] < END)].sort_index()

# Identify the required inputs and targets, removing duplicate column names.
# Check only variables actually used by the model rather than relying on ok_A/B.
used = list(dict.fromkeys(A_COLS + B_COLS + PHYS_COLS + CF_COLS + [PRICE]))

# Check for missing or infinite values in every required hourly observation.
df["finite"] = np.isfinite(df[used].to_numpy(float)).all(axis=1)

# Assess completeness at the daily level, accounting for 23/24/25-hour days.
days = df.groupby("day_D").agg(finite=("finite", "all"), n=("hour_index", "size"),
                               n_unique=("hour_index", "nunique"), expected=("hours_in_day", "first"))

# Retain days with valid inputs and targets, all expected hourly observations, no duplicated hour 
# indices and complete historical price profiles (proposed model and benchmarks use the same sample)
good = (days["finite"] & (days["n"] == days["expected"])
        & (days["n_unique"] == days["n"])
        & lags_ok.reindex(days.index, fill_value=False))
df = df[df["day_D"].isin(days.index[good])].drop(columns="finite")

# Report sample coverage and check the physical bounds of capacity factors.
print(f"Days kept: {good.sum()} | dropped: {(~good).sum()}")
print(df.groupby(df["day_D"].dt.year)["day_D"].nunique().to_string())
out = ((df[CF_COLS] < 0) | (df[CF_COLS] > 1)).sum().sum()
print(f"Capacity factors outside [0, 1]: {int(out)}")


# %%
#________________________3. DAILY SEQUENCES, MASK AND TENSORS_________________________

import torch
from torch.utils.data import DataLoader, TensorDataset

# One block per local day, padded to 25 hours. Each group of columns becomes an array (days, variables, hours),
# as Conv1d wants. The mask is 1 on real hours and 0 on padding, so losses ignore padded hours.
def to_daily(part, groups):
    days = part["day_D"].unique()
    row = np.searchsorted(days, part["day_D"].to_numpy())  # day of each hour
    pos = part["hour_index"].to_numpy()                    # hour in its day

    arrays = []
    for cols in groups:
        a = np.zeros((len(days), MAX_HOURS, len(cols)), dtype="float32")
        a[row, pos] = part[cols].to_numpy("float32")
        arrays.append(a.transpose(0, 2, 1))
    mask = np.zeros((len(days), MAX_HOURS), dtype="float32")
    mask[row, pos] = 1.0
    return arrays, mask

# One expanding window: train on days before `cut`, validate on
# [cut, end). For the final refit: cut = TEST_START, end = END.
# Everything estimated from data uses the training part only.
def make_tensors(df, cut, end, batch_size=BATCH_SIZE, seed=SEED):
    train = df[df["day_D"] < cut].copy()
    val = df[(df["day_D"] >= cut) & (df["day_D"] < end)].copy()

    # Network inputs normalised with training statistics
    in_cols = list(dict.fromkeys(A_COLS + B_COLS))   # hour/doy in both
    mean, std = train[in_cols].mean(), train[in_cols].std().replace(0, 1)
    train[in_cols] = (train[in_cols] - mean) / std
    val[in_cols] = (val[in_cols] - mean) / std

    # Window constants: knots = quantiles of the actual residual load (GW); loss scales = mean absolute 
    # deviation of price and of the capacity factors. Kept with mean/std to reuse the final model.
    res = train["load_gw"] - sum(train[f"cf_{k}"] * train[f"cap_{k}_phys"]
                                 for k in TECH)
    cf = train[CF_COLS]
    info = {"mean": mean, "std": std,
            "knots": res.quantile(KNOT_Q).to_numpy("float32"),
            "price_mean": train[PRICE].mean(),
            "cf_mean": cf.mean().to_numpy("float32"),
            "scale_price": (train[PRICE] - train[PRICE].mean()).abs().mean(),
            "scale_cf": (cf - cf.mean()).abs().mean().mean(),
            "load_mean": train["load_gw"].mean(),
            "load_std": train["load_gw"].std()}

    # Daily tensors: (X_A, X_B, phys, Y_cf, Y_price, mask)
    groups = [A_COLS, B_COLS, PHYS_COLS, CF_COLS, [PRICE]]
    tr, m_tr = to_daily(train, groups)
    va, m_va = to_daily(val, groups)
    train_set = TensorDataset(*map(torch.tensor, tr + [m_tr]))
    val_data = tuple(map(torch.tensor, va + [m_va]))

    # Shuffle whole training days; own generator for reproducibility
    loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    return loader, val_data, info


# %%
### Check on one window (validation 2024)
year = 2024
loader, val_data, info = make_tensors(df, f"{year}-01-01",
                                      f"{year + 1}-01-01")
names = ["X_A", "X_B", "phys", "Y_cf", "Y_price", "mask"]
for name, t in zip(names, next(iter(loader))):
    print(f"batch {name}: {tuple(t.shape)}")
xa, xb, phys, y_cf, y_p, m = val_data

# The mask counts exactly the hours of the year; days have 23-25 hours
rows = df["day_D"].dt.year == year
print(f"Real hours: mask {int(m.sum())} | table {rows.sum()}")
print(f"Hours per day: {sorted(set(m.sum(dim=1).int().tolist()))}")

# Padding is exactly zero in every input
pad = m == 0
for name, t in [("X_A", xa), ("X_B", xb), ("phys", phys)]:
    print(f"Largest |{name}| on padding: "
          f"{t.transpose(1, 2)[pad].abs().max():.2f}")

# Same prices as the hourly table
print(f"Price sum: tensor {y_p.sum():.0f} | "
      f"table {df.loc[rows, PRICE].sum():.0f}")

# Window constants, all from the training years 2019-2023
print("Knots (GW, training residual load):", info["knots"].round(1))
print(f"Loss scales: price {info['scale_price']:.2f} EUR/MWh | "
      f"capacity factors {info['scale_cf']:.4f}")




# %%
#___________________________4. MODEL SPECIFICATION___________________________
import torch.nn as nn
import torch.nn.functional as F

### Module A: TCN, from the weather of D to three capacity factors. Dilated convolutions 
# over the 25 hours: each hour also sees its neighbours (shape of the day).
#  With kernel_size=1 would make it an hourly MLP.
class TCN(nn.Module):
    def __init__(self, n_inputs, n_outputs, channels=32, kernel_size=3,
                 dilations=(1, 2), dropout=0.1):
        super().__init__()
        # One convolutional layer per dilation; with "same" keeps 25 hours no random 
        self.hidden = nn.ModuleList()
        n_in = n_inputs
        for d in dilations:
            self.hidden.append(nn.Conv1d(n_in, channels, kernel_size,
                                         dilation=d, padding="same"))
            n_in = channels
        self.dropout = nn.Dropout(dropout)
        # Output: for each hour, hidden channels -> 3 capacity factors
        self.output = nn.Conv1d(channels, n_outputs, kernel_size=1)

    def forward(self, x, mask):
        # Padded hours are "zeroed" in the input and after each layer, so they never enter the computation of the real hours
        m = mask.unsqueeze(1)
        x = x * m
        for conv in self.hidden:
            x = self.dropout(torch.relu(conv(x)) * m)
        return torch.sigmoid(self.output(x))       # between 0 and 1


### Module B: merit-order curve
# An hourly MLP (kernel-1 convolutions) reads the B inputs and returns the curve of that hour: 
# a level and one slope per segment. The price is the curve read at the residual load. 
# Slopes >= 0: the price never falls when the residual load rises (imposed monotonicity).
class MeritOrder(nn.Module):
    def __init__(self, n_inputs, knots, price_mean, price_scale,
                 hidden=32, n_layers=2, dropout=0.1):
        super().__init__()
        # Constants, saved as buffers: part of the model, never trained
        width = float(knots[-1] - knots[0]) / (len(knots) - 1)
        assert (np.diff(knots) > 0).all(), "knots must be increasing"
        assert price_scale > 0 and width > 0, "scales must be positive"
        self.register_buffer("knots", torch.tensor(knots).view(1, -1, 1))
        self.register_buffer("price_mean", torch.tensor(float(price_mean)))
        self.register_buffer("price_scale", torch.tensor(float(price_scale)))
        self.register_buffer("width", torch.tensor(width))
        self.mid = len(knots) // 2                  # middle knot: anchor

        # Hourly MLP; outputs: level + (knots + 1) slopes
        layers, n_in = [], n_inputs
        for _ in range(n_layers):
            layers += [nn.Conv1d(n_in, hidden, kernel_size=1), nn.ReLU(),
                       nn.Dropout(dropout)]
            n_in = hidden
        layers.append(nn.Conv1d(n_in, len(knots) + 2, kernel_size=1))
        self.mlp = nn.Sequential(*layers)

    def curve(self, x):
        # The MLP works near 0: outputs are rescaled to EUR/MWh
        out = self.mlp(x)
        level = self.price_mean + self.price_scale * out[:, :1]
        slopes = self.price_scale / self.width * F.softplus(out[:, 1:])
        return level, slopes            # EUR/MWh, EUR/MWh per GW

    def segments(self, r):
        # Part of r in each segment: below the first knot (<= 0), inside
        # each of the 4 inner segments, above the last knot (>= 0)
        k = self.knots
        below = torch.clamp(r - k[:, :1], max=0)
        inside = torch.clamp(r - k[:, :-1], min=0)
        inside = torch.minimum(inside, k[:, 1:] - k[:, :-1])
        above = torch.clamp(r - k[:, -1:], min=0)
        return torch.cat([below, inside, above], dim=1)

    def forward(self, x, res):
        level, slopes = self.curve(x)
        # Price at the middle knot + climb (or descent) from there to res
        mid = self.knots[:, self.mid:self.mid + 1]
        steps = self.segments(res) - self.segments(mid)
        return level + (slopes * steps).sum(dim=1, keepdim=True)


### Module C: A -> residual load -> B
# One network: the forward runs the whole chain, so one backward reaches both modules. 
# cf (optional) replaces A with actual capacity factors: never in training, only for the oracle diagnostic.
class MeritOrderNet(nn.Module):
    def __init__(self, n_a, n_b, info, a_args=None, b_args=None):
        super().__init__()
        self.a = TCN(n_a, len(TECH), **(a_args or {}))
        self.b = MeritOrder(n_b, info["knots"], info["price_mean"],
                            info["scale_price"], **(b_args or {}))
        # A starts at the average capacity factors of the training period (output bias = logit of the mean), 
        # not at 0.5: the first residual loads, and so the first prices, are realistic
        p = torch.tensor(info["cf_mean"]).clamp(0.01, 0.99)
        with torch.no_grad():
            self.a.output.bias.copy_(torch.log(p / (1 - p)))

    def forward(self, xa, xb, phys, mask, cf=None):
        if cf is None:
            cf = self.a(xa, mask)
        load, cap = phys[:, :1], phys[:, 1:]                # GW, raw
        res = load - (cf * cap).sum(dim=1, keepdim=True)    # residual load
        return self.b(xb, res), cf


### Masked MAE
# Average error over real hours only; works for the price (days, 1, 25) and for the capacity factors (days, 3, 25)
def masked_mae(pred, y, mask):
    m = mask.unsqueeze(1)
    return ((pred - y).abs() * m).sum() / (m.sum() * y.shape[1])


# %%
### Checks before training (window 2024, untrained network)
torch.manual_seed(SEED)
model = MeritOrderNet(len(A_COLS), len(B_COLS), info)
model.eval()                                    # dropout off for checks
for name, part in [("A", model.a), ("B", model.b)]:
    print(f"Parameters {name}: {sum(p.numel() for p in part.parameters())}")

xa, xb, phys, y_cf, y_p, m = val_data
# no_grad not to accumulate gradients and use less memory in this step
with torch.no_grad():
    price, cf = model(xa, xb, phys, m)
print(f"Output shapes: price {tuple(price.shape)} | cf {tuple(cf.shape)}")

# 1. Initial loss: same order as simple constant predictions
p_mean = torch.full_like(y_p, float(info["price_mean"]))
print(f"Initial price MAE: {masked_mae(price, y_p, m):.2f} | "
      f"training mean: {masked_mae(p_mean, y_p, m):.2f} EUR/MWh")
cf_05 = torch.full_like(y_cf, 0.5)
print(f"Initial CF MAE: {masked_mae(cf, y_cf, m):.4f} | "
      f"predicting 0.5: {masked_mae(cf_05, y_cf, m):.4f}")

# 2. Monotone curve: one hour (first day, 13th hour) read on a grid of
# residual loads from -10 to 90 GW
grid = torch.linspace(-10, 90, 201).view(1, 1, -1)
x_hour = xb[:1, :, 12:13].expand(-1, -1, grid.shape[-1])
with torch.no_grad():
    curve = model.b(x_hour, grid)
print(f"Curve: {curve[0, 0, 0]:.1f} -> {curve[0, 0, -1]:.1f} EUR/MWh | "
      f"non-decreasing: {bool((curve.diff(dim=-1) >= -1e-4).all())}")

# 3. Padding: noise on padded hours of every input must not move the
# predictions on real hours
pad = (1 - m).unsqueeze(1)
noisy = [t + torch.randn_like(t) * pad for t in (xa, xb, phys)]
with torch.no_grad():
    price_n, cf_n = model(*noisy, m)
real = m.unsqueeze(1)
change = max(((price_n - price).abs() * real).max(),
             ((cf_n - cf).abs() * real).max())
print(f"Largest change on real hours: {change:.1e}")

# 4. Gradients: the price loss alone must reach both A and B (the chain
# is not broken); the capacity-factor loss alone reaches A only
def grad_norm(part):
    g = [p.grad.norm() for p in part.parameters() if p.grad is not None]
    return float(torch.stack(g).norm()) if g else 0.0

xa_b, xb_b, phys_b, ycf_b, yp_b, m_b = next(iter(loader))
for name in ["price loss", "CF loss"]:
    model.zero_grad()
    price_b, cf_b = model(xa_b, xb_b, phys_b, m_b)
    loss = (masked_mae(price_b, yp_b, m_b) if name == "price loss"
            else masked_mae(cf_b, ycf_b, m_b))
    loss.backward()
    print(f"{name}: gradient A {grad_norm(model.a):.2e} | "
          f"B {grad_norm(model.b):.2e}")
model.zero_grad()



# %%
#____________________________6. LOSS DEFINITION AND TRAINING____________________________
import copy
import matplotlib.pyplot as plt

### Joint loss
# Normalise the two MAEs using their training scales to make errors with different units comparable. 
# Lambda controls the relative weight of renewable generation forecasting in the joint objective.
def joint_loss(price, cf, y_p, y_cf, mask, info,
               lam=1.0, w_price=1.0):
    loss = 0.0

    # Exclude inactive objectives from the computational graph.
    # This prevents updates to inactive modules through weight decay.
    if w_price > 0:
        loss_p = masked_mae(price, y_p, mask) / info["scale_price"]
        loss = loss + w_price * loss_p

    if lam > 0:
        loss_cf = masked_mae(cf, y_cf, mask) / info["scale_cf"]
        loss = loss + lam * loss_cf
    return loss


### Model evaluation
# Evaluate training and validation data under the same conditions: fixed model weights, 
# dropout disabled and no gradient tracking. Report errors in their original units, pooling all real hours.
def evaluate(model, data, oracle=False):

    xa, xb, phys, y_cf, y_p, m = data
    model.eval()
    with torch.no_grad():
        # Oracle mode bypasses A using observed capacity factors.
        price, cf = model(xa, xb, phys, m,
                          cf=y_cf if oracle else None)

    # Aggregate over days and hours (dimensions 0 and 2), retaining a separate MAE for each renewable technology.
    by_tech = ((cf - y_cf).abs() * m.unsqueeze(1)).sum(
        dim=(0, 2)) / m.sum()
    return (masked_mae(price, y_p, m).item(),
            masked_mae(cf, y_cf, m).item(),
            by_tech.cpu().numpy())


### Training with early stopping
# Jointly optimise A and B through a single backward pass. The joint loss guides parameter 
# updates, while validation price MAE determines the best checkpoint, as price is the primary target.
def train_model(model, loader, val_data, info, lam=1.0, lr=1e-3,
                weight_decay=0.0, max_epochs=200, patience=12,
                w_price=1.0, oracle=False, eval_train=True):

    # Diagnostic modes: w_price=0 isolates A; oracle=True isolates B by replacing A's predictions with observed capacity.
    if oracle:
        lam = 0.0

    if w_price <= 0 and lam <= 0:
        raise ValueError("At least one loss must be active.")

    # One optimizer manages the parameters of both modules.
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=weight_decay)

    # Access the full training set for end-of-epoch evaluation.
    train_data = loader.dataset.tensors

    history = {"price_train": [], "price_val": [],
               "cf_train": [], "cf_val": []}
    # Select the checkpoint using the primary objective,
    # or capacity-factor MAE when testing A independently.
    key = "price_val" if w_price > 0 else "cf_val"
    best_loss, best_epoch = float("inf"), 0

    for epoch in range(1, max_epochs + 1):

        # Parameter updates
        model.train()                        # activate dropout
        for xa, xb, phys, y_cf, y_p, m in loader:

            # Reset accumulated gradients before the next batch.
            # Unused parameters retain None rather than zero gradients.
            optimizer.zero_grad(set_to_none=True)
            price, cf = model(xa, xb, phys, m,
                              cf=y_cf if oracle else None)
            loss = joint_loss(price, cf, y_p, y_cf, m,
                              info, lam, w_price)

            # Price gradients propagate through B and the residual
            # load back to A; CF gradients reach only A.
            loss.backward()
            optimizer.step()

        # Final refit: train for a fixed number of epochs without validation.
        if val_data is None:
            continue
        # End-of-epoch evaluation
        # Measure both objectives separately using the updated weights and dropout disabled, making train/validation MAEs comparable.
        p_val, cf_val, _ = evaluate(model, val_data, oracle)
        history["price_val"].append(p_val)
        history["cf_val"].append(cf_val)

        # Optional training evaluation: disable during hyperparameter tuning to avoid an extra forward pass over the training set.
        if eval_train:
            p_tr, cf_tr, _ = evaluate(model, train_data, oracle)
            history["price_train"].append(p_tr)
            history["cf_train"].append(cf_tr)

        # Checkpoint selection and early stopping
        current = history[key][-1]

        # Detect numerical instability instead of silently continuing.
        if not np.isfinite(current):
            raise FloatingPointError(
                f"{key} not finite at epoch {epoch}")

        if current < best_loss:
            best_loss, best_epoch = current, epoch

            # Store an independent copy of the best parameters, unaffected by subsequent optimizer updates.
            best_weights = copy.deepcopy(model.state_dict())

        # Stop when validation no longer improves. Setting patience=None disables early stopping for small tests.
        elif patience is not None and epoch - best_epoch >= patience:
            break

    if val_data is None:                 # final refit: keep last weights
        return model, history, max_epochs
    model.load_state_dict(best_weights)
    return model, history, best_epoch


### Training and validation curves
# Monitor the two objectives separately to detect overfitting and potential trade-offs between price and renewable accuracy.
def plot_history(history, best_epoch, title=""):

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    panels = [("price", "Price MAE (EUR/MWh)"),
              ("cf", "Capacity factor MAE")]

    for ax, (key, label) in zip(axes, panels):
        train = history[f"{key}_train"]
        val = history[f"{key}_val"]
        epochs = range(1, len(val) + 1)

        if train:
            ax.plot(epochs, train, label="Training")
        ax.plot(epochs, val, label="Validation")

        # Mark the epoch corresponding to the selected checkpoint.
        ax.axvline(best_epoch, color="gray", linestyle="--",
                   label=f"Best epoch ({best_epoch})")

        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)

        # Log scale highlights relative improvements in MAE. Use a linear scale when errors include zero (oracle mode).
        if min(train + val) > 0:
            ax.set_yscale("log")
        ax.legend()
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


# %%
### SANITY CHECKS WITH TRAINING

# 1. Small-sample overfitting: A alone, B alone, A + B
# Train and evaluate on the same 8 days, spread over the training period (different weather and markets). 
# No dropout, no weight decay, no early stopping (check memorisation not generalisation)
# A alone: price loss off. B alone: oracle, B reads the actual residual load. A + B: the joint model as it will be trained.
idx = torch.linspace(0, len(loader.dataset) - 1, 8).long()
few = tuple(t[idx] for t in loader.dataset.tensors)
small_loader = DataLoader(TensorDataset(*few), batch_size=8)
no_dropout = {"dropout": 0.0}
modes = {"A alone": {"w_price": 0.0},
         "B alone (oracle)": {"oracle": True},
         "A + B": {}}

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for name, switches in modes.items():
    torch.manual_seed(SEED)                     # same initial weights
    model = MeritOrderNet(len(A_COLS), len(B_COLS), info,
                          no_dropout, no_dropout)
    oracle = switches.get("oracle", False)
    p0, cf0, _ = evaluate(model, few, oracle)  # before training
    model, history, _ = train_model(
        model, small_loader, few, info, max_epochs=1000, patience=None,
        eval_train=False, **switches)
    p1, cf1, _ = evaluate(model, few, oracle)  # best epoch
    epochs = range(1, len(history["price_val"]) + 1)

    # Report and plot only the objectives each experiment trains
    if switches.get("w_price", 1.0) > 0:
        print(f"{name:17} price MAE {p0:7.2f} -> {p1:6.2f} EUR/MWh")
        axes[0].plot(epochs, history["price_val"], label=name)
    if not oracle:
        print(f"{name:17} CF MAE    {cf0:7.4f} -> {cf1:6.4f}")
        axes[1].plot(epochs, history["cf_val"], label=name)

for ax, label in zip(axes, ["Price MAE (EUR/MWh)", "Capacity factor MAE"]):
    ax.set_xlabel("Update (1 batch = 8 days)")
    ax.set_ylabel(label)
    ax.legend()
fig.suptitle("Small-sample overfitting (8 days)")
plt.tight_layout()
plt.show()

# 2. Reproducibility
# Two short trainings on the 2024 window with the same seed should give the same validation errors. 
# The loader is rebuilt each time, so its shuffle generator moves on after every epoch.
runs = []
for _ in range(2):
    loader_r, val_r, info_r = make_tensors(df, "2024-01-01", "2025-01-01")
    torch.manual_seed(SEED)
    model = MeritOrderNet(len(A_COLS), len(B_COLS), info_r)
    _, history, _ = train_model(model, loader_r, val_r, info_r,
                                max_epochs=5, patience=None,
                                eval_train=False)
    runs.append(np.array(history["price_val"] + history["cf_val"]))

# Identical, or equal up to float rounding (non-deterministic kernels)
diff = np.abs(runs[0] - runs[1]).max()
if diff == 0:
    print("Reproducibility: OK (identical)")
elif np.allclose(runs[0], runs[1], rtol=1e-5, atol=1e-8):
    print(f"Reproducibility: OK up to rounding (max diff {diff:.1e})")
else:
    print(f"Reproducibility: NOT OK (max diff {diff:.1e})")



# %%
#___________________8. TRAINING ON THE VALIDATION WINDOWS____________________
import time

### Expanding windows
# Train a new model for each validation year using all preceding years. Normalisation statistics, 
# knots and loss scales are computed separately from each training set to prevent information leakage.
# model_args and train_args allow architectural and training settings to be changed without modifying the function (e.g. during Optuna).
def run_windows(df, years=VAL_YEARS, model_args=None, train_args=None,
                seed=SEED, plot=True, model_cls=None):
    rows, runs = [], {}
    for year in years:

        # Construct the expanding training set and its validation window.
        loader, val_data, info = make_tensors(
            df, f"{year}-01-01", f"{year + 1}-01-01", seed=seed)

        # Reset the seed to ensure consistent random initialisation.
        # Each window is trained independently, without carrying over
        # previously learned parameters.
        torch.manual_seed(seed)
        model = (model_cls or MeritOrderNet)(len(A_COLS), len(B_COLS), info,
                                             **(model_args or {}))

        # Measure training time to assess the computational cost
        # of subsequent experiments and hyperparameter optimisation.
        start = time.perf_counter()
        model, history, best_epoch = train_model(
            model, loader, val_data, info, **(train_args or {}))

        # Evaluate the checkpoint selected by early stopping.
        price_mae, cf_mae, by_tech = evaluate(model, val_data)
        # Record price accuracy and both aggregate and technology-
        # specific capacity-factor errors to assess the two modules.
        rows.append({"year": year, "price_mae": price_mae,
                     "cf_mae": cf_mae,
                     **{f"cf_{k}": v for k, v in zip(TECH, by_tech)},
                     "best_epoch": best_epoch,
                     "minutes": (time.perf_counter() - start) / 60})

        # Retain the trained model, learning curves and window-specific
        # statistics for subsequent diagnostics without retraining.
        runs[year] = (model, history, info)
        if plot:
            plot_history(history, best_epoch,
                         title=f"Validation {year}")
    return pd.DataFrame(rows).set_index("year"), runs


# %%
### First training: validation 2024 (check on a first window before the full training)
# Assess convergence, forecasting accuracy and computational cost on a single window before training the remaining models.
results, runs = run_windows(df, years=[2024])
print(results.round(4).to_string())

# %%
### Default configuration on the remaining validation windows
# Train the remaining windows using the same configuration (Reuse the 2024 results to avoid computation)
more_results, more_runs = run_windows(df, years=[2022, 2023])
results = pd.concat([more_results, results])
runs.update(more_runs)
print(results.round(4).to_string())

# Give each validation year equal weight in the aggregate metrics.
print("\nAverage over the windows:")
print(results[["price_mae", "cf_mae"]].mean().round(4).to_string())


# %%
#_______________________________ 9. BENCHMARKS ______________________________
from sklearn.linear_model import LassoLarsIC
from sklearn.preprocessing import StandardScaler

### Historical price retrieval
# Retrieve the price of the same local hour k calendar days earlier. 
def lag_price(part, k):
    pos = (part["day_D"] - day0).dt.days.to_numpy() - k
    return P[pos, part["hour_local"].to_numpy()]


### Naive (Lago et al., 2021)
# Persistence benchmark accounting for weekly seasonality: use D-1 from Tuesday to Friday 
# and D-7 on Monday and weekends, when the previous day's consumption and price profiles may differ.
def naive(part):
    weekly = part["weekday"].isin([0, 5, 6]).to_numpy()
    return np.where(weekly, lag_price(part, 7), lag_price(part, 1))


### Adapted LEAR (Lago et al., 2021)
# Estimate a separate Lasso regression for each local hour, combining historical daily price profiles with exogenous market fundamentals.
# Unlike original LEAR, the model estimated once per expanding window rather than recalibrated daily like our model.
# Regional weather variables used to construct renewable generation proxies.
LAND = [f"ws10_cubed_{r}" for r in REGIONS[:6]]
OFF = [f"ws10_cubed_{r}" for r in REGIONS[6:]]
RAD = [f"radiation_wm2_{r}" for r in REGIONS[:6]]

# Additional exogenous variables representing fuel costs and calendar effects.
EXO = (["ttf_eur_mwh", "eua_eur_t", "coal_aus_usd_t", "coal_saf_usd_t",
        "holiday_national"] + [f"wd_{d}" for d in range(7)])

def lear(df, cut, end):
    # Use the same chronological training and validation split as model C.
    train = df[df["day_D"] < cut]
    val = df[(df["day_D"] >= cut) & (df["day_D"] < end)]

    # Robust price scaling using the training median and median absolute deviation (MAD).
    med = train[PRICE].median()
    mad = 1.4826 * (train[PRICE] - med).abs().median()

    if not np.isfinite(mad) or mad <= 0:
        raise ValueError("Invalid price scale (MAD) for LEAR")
    def features(part):
        # Retrieve the full 24-hour price profiles of D-1, D-2, D-3 and D-7.
        # Each hourly prediction can therefore use the entire historical
        # daily price structure rather than only the corresponding hour.
        pos = (part["day_D"] - day0).dt.days.to_numpy()
        lags = np.hstack([P[pos - k] for k in LAGS])     # 96 price features
        exo = np.column_stack([
            part["load_gw"],
            part["cap_onshore_gw"] * part[LAND].mean(axis=1),
            part["cap_offshore_gw"] * part[OFF].mean(axis=1),
            part["cap_pv_gw"] * part[RAD].mean(axis=1),
            part[EXO]])

        # Apply the inverse hyperbolic sine transformation to historical
        # prices to compress extreme values while accommodating negative prices.
        return np.hstack([np.arcsinh((lags - med) / mad), exo])

    # Construct predictors and apply the same price transformation to the target.
    X_tr, X_va = features(train), features(val)
    y_tr = np.arcsinh((train[PRICE].to_numpy() - med) / mad)
    pred = np.empty(len(val))

    # Estimate 24 separate regres to capture hour-specific relationships with prices, historical obs and fundamentals.
    for h in range(24):
        tr = (train["hour_local"] == h).to_numpy()
        va = (val["hour_local"] == h).to_numpy()

        # Standardise predictors using hour-specific training statistics and select the Lasso penalty with AIC
        scaler = StandardScaler().fit(X_tr[tr])
        lasso = LassoLarsIC(criterion="aic").fit(scaler.transform(X_tr[tr]), y_tr[tr])
        z = lasso.predict(scaler.transform(X_va[va]))
        # Invert the asinh transformation to recover forecasts in EUR/MWh.
        pred[va] = np.sinh(z) * mad + med
    return val, pred

### Generic TCN: same inputs and training as C, no economic structure
# (train with lam = 0). Reuses the TCN of module A with a linear output.
class GenericTCN(TCN):
    def __init__(self, n_a, n_b, info, **tcn_args):
        super().__init__(n_a + n_b + 1, 1, **tcn_args)
        for name in ["price_mean", "load_mean", "load_std"]:
            self.register_buffer(name, torch.tensor(float(info[name])))
        self.register_buffer("price_scale",
                             torch.tensor(float(info["scale_price"])))

    def forward(self, xa, xb, phys, mask, cf=None):
        m = mask.unsqueeze(1)
        load = (phys[:, :1] - self.load_mean) / self.load_std
        x = torch.cat([xa, xb, load], dim=1) * m
        for conv in self.hidden:
            x = self.dropout(torch.relu(conv(x)) * m)
        price = self.price_mean + self.price_scale * self.output(x)
        return price, torch.zeros_like(xa[:, :3])   # no capacity factors


# %%
### Check: comparable size, output shapes (window 2024, untrained)
loader, val_data, info = make_tensors(df, "2024-01-01", "2025-01-01")
torch.manual_seed(SEED)
for name, model in [("C", MeritOrderNet(len(A_COLS), len(B_COLS), info)),
                    ("Generic TCN", GenericTCN(len(A_COLS), len(B_COLS),
                                               info))]:
    n_par = sum(p.numel() for p in model.parameters())
    with torch.no_grad():
        price, _ = model.eval()(*val_data[:3], val_data[5])
    print(f"{name:12} parameters {n_par:6} | price {tuple(price.shape)}")


# %%
### Naive MAE per validation window: denominator of the relative MAE
naive_mae = pd.Series({
    year: np.abs(naive(v) - v[PRICE].to_numpy()).mean()
    for year in VAL_YEARS
    for v in [df[df["day_D"].dt.year == year]]}, name="naive_mae")
print(naive_mae.round(2).to_string())

# %%
### Relative MAE of C on the validation windows (model selection metric)
rel_c = results["price_mae"] / naive_mae
print(rel_c.round(3).to_string())
print(f"Average relative MAE of C: {rel_c.mean():.3f} "
      f"(price lags in B: {USE_PRICE_LAGS})")


# %%
#_________________________10. HYPERPARAMETER TUNING__________________________
import optuna
N_TRIALS = 3            # few on synthetic data (code test); 20-30 on real

### Objective function
# Minimise the average relative MAE, giving equal weight to each validation year.
def objective(trial):
    drop = trial.suggest_categorical("dropout", [0.0, 0.1, 0.2])
    model_args = {
        "a_args": {"channels": trial.suggest_categorical("channels_a",
                                                         [32, 64]),
                   "dropout": drop},
        "b_args": {"hidden": trial.suggest_categorical("hidden_b", [32, 64]),
                   "dropout": drop}}
    train_args = {"lr": trial.suggest_float("lr", 3e-4, 3e-3, log=True),
                  "lam": trial.suggest_float("lam", 0.1, 10.0, log=True)}

    # Disable training-set evaluation and plotting to reduce computational cost.
    res, _ = run_windows(df, model_args=model_args,
                         train_args={**train_args, "eval_train": False},
                         plot=False)
    # Retain configuration and validation results for the final comparison and refit.
    trial.set_user_attr("args", [model_args, train_args])
    trial.set_user_attr("results", res.reset_index().to_dict("records"))
    return (res["price_mae"] / naive_mae).mean()

### Hyperparameter optimisation
# Evaluate the default configuration first to measure the improvement from tuning.
study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=SEED))
study.enqueue_trial({"dropout": 0.1, "channels_a": 32, "hidden_b": 32,
                     "lr": 1e-3, "lam": 1.0})
study.optimize(objective, n_trials=N_TRIALS)

print(study.trials_dataframe(attrs=("number", "value", "params"))
      .sort_values("value").round(4).to_string(index=False))
best = study.best_trial
# Recover the selected configuration and its window-specific results.
final_model_args, final_train_args = best.user_attrs["args"]
final_results = pd.DataFrame(best.user_attrs["results"]).set_index("year")
final_epochs = final_results["best_epoch"].tolist()      # for the refit
print(f"Selected: {study.best_params} | epochs {final_epochs}")


# %%
### Robustness: the selected configuration with 3 seeds
# Reuse the original seed's result and test sensitivity to initialisation and batch order.
seed_rel = [study.best_value] + [
    (run_windows(df, model_args=final_model_args,
                 train_args={**final_train_args, "eval_train": False},
                 seed=s, plot=False)[0]["price_mae"] / naive_mae).mean()
    for s in [1, 2]]
print(f"Relative MAE {np.mean(seed_rel):.3f} ± "
      f"{np.std(seed_rel, ddof=1):.3f} over 3 seeds "
      f"{np.round(seed_rel, 3).tolist()}")



# %%
#___________________________12. FINAL REFIT AND TEST_________________________
# Refit on all pre-test observations using the median best epoch from validation.
# The test set is not involved in parameter updates or checkpoint selection.
loader, test_data, info = make_tensors(df, TEST_START, END)
torch.manual_seed(SEED)
final_net = MeritOrderNet(len(A_COLS), len(B_COLS), info, **final_model_args)
final_net, _, _ = train_model(final_net, loader, None, info,
                              max_epochs=int(np.median(final_epochs)),**final_train_args)

# Save the trained weights, architecture and preprocessing statistics.
torch.save({"weights": final_net.state_dict(), "info": info,
            "model_args": final_model_args}, ROOT / "DATA" / "network_C.pt")
# Out-of-sample evaluation in original units.
price_mae, cf_mae, by_tech = evaluate(final_net, test_data)
print(f"Test 2025-26: price MAE {price_mae:.2f} EUR/MWh | CF MAE "
      f"{cf_mae:.4f} {dict(zip(TECH, by_tech.round(4)))}")



# %%
#____________________________13. FINAL COMPARISON____________________________
# Train the generic benchmark and the ablation using the selected configuration
no_cf = {**final_train_args, "lam": 0.0, "eval_train": False}
gen_res, _ = run_windows(df, model_cls=GenericTCN, plot=False,
                         model_args=final_model_args["a_args"], train_args=no_cf)
lam0_res, _ = run_windows(df, model_args=final_model_args,
                          train_args=no_cf, plot=False)
lear_val = [lear(df, f"{y}-01-01", f"{y + 1}-01-01") for y in VAL_YEARS]
# Reuse the validation results of the selected C configuration from Optuna.
mae = pd.DataFrame({
    "Naive": naive_mae,
    "LEAR": [np.abs(p - v[PRICE].to_numpy()).mean() for v, p in lear_val],
    "Generic TCN": gen_res["price_mae"],
    "C, lam = 0": lam0_res["price_mae"],
    "C": final_results["price_mae"]})

# Test: models refitted on all days before 2025 (loader of block 12)
test = df[df["day_D"] >= TEST_START]
y = test[PRICE].to_numpy()
torch.manual_seed(SEED)
gen_net = GenericTCN(len(A_COLS), len(B_COLS), info,
                     **final_model_args["a_args"])
gen_net, _, _ = train_model(gen_net, loader, None, info,
                            max_epochs=int(gen_res["best_epoch"].median()),
                            **{**final_train_args, "lam": 0.0})
mae.loc["Test 2025-26"] = {
    "Naive": np.abs(naive(test) - y).mean(),
    "LEAR": np.abs(lear(df, TEST_START, END)[1] - y).mean(),
    "Generic TCN": evaluate(gen_net, test_data)[0], "C": price_mae}

### Results and visualisation
# Normalise errors by the naive MAE of each period; values below 1 indicate improvement.
mae.index = mae.index.astype(str)
rel = mae.div(mae["Naive"], axis=0)                 # relative MAE
print("MAE (EUR/MWh):\n", mae.round(2).to_string())
print("\nRelative MAE (model / naive):\n", rel.round(3).to_string())
print("\nAverage over validation windows:\n",
      rel.iloc[:len(VAL_YEARS)].mean().round(3).to_string())

ax = rel.plot.bar(figsize=(9, 4), rot=0)
ax.axhline(1, color="gray", linestyle="--", linewidth=1)   # naive level
ax.set_ylabel("MAE / naive MAE")
ax.set_title("Benchmark comparison: validation windows and test")
ax.legend(bbox_to_anchor=(1, 1), loc="upper left")
plt.tight_layout()
plt.show()

# %%
#_____________________________ 14. DIAGNOSTICS ______________________________
### Oracle: replace predicted capacity factors with observed ones
print(f"Price MAE: C {price_mae:.2f} | Oracle {evaluate(final_net, test_data, oracle=True)[0]:.2f} EUR/MWh")

### Renewable generation: A vs TSO on common available hours
xa, xb, phys, _, _, m = test_data
with torch.no_grad():
    gen_a = 1000 * (final_net.eval().a(xa, m) * phys[:, 1:]).sum(dim=1)[m == 1].numpy()
test = df[(df["day_D"] >= TEST_START) & (df["day_D"] < END)]
actual = test[[f"gen_{k}_mw" for k in TECH]].sum(axis=1).to_numpy()
tso = test[[f"bench_tso_{k}_mw" for k in TECH]].sum(axis=1, min_count=len(TECH)).to_numpy()
valid = np.isfinite(tso)
if valid.any():
    print(f"Generation MAE (MW): A {np.abs(gen_a - actual)[valid].mean():.0f} | TSO {np.abs(tso - actual)[valid].mean():.0f}")

### Learned merit-order curves: vary residual load while holding market inputs fixed
xa, xb, phys, _, y_p, m = loader.dataset.tensors
train = df[df["day_D"] < TEST_START]
days_tr = np.sort(train["day_D"].unique())
grid = torch.linspace(-10, 80, 181).view(1, 1, -1)
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
dates = ["2021-06-16", "2022-08-24", "2024-06-19"]
for row in train.loc[train["day_D"].isin(pd.to_datetime(dates)) & (train["hour_local"] == 18)].itertuples():
    i, h = np.searchsorted(days_tr, row.day_D.to_datetime64()), int(row.hour_index)
    with torch.no_grad():
        curve = final_net.b(xb[i:i+1, :, h:h+1].expand(-1, -1, 181), grid)
        res = phys[i, 0, h] - (final_net.a(xa[i:i+1], m[i:i+1])[0, :, h] * phys[i, 1:, h]).sum()
    line, = ax.plot(grid.flatten(), curve.flatten(), label=str(row.day_D)[:10])
    ax.scatter(res, y_p[i, 0, h], color=line.get_color())
ax.set(xlabel="Residual load (GW)", ylabel="Price (EUR/MWh)", title="Learned merit-order curves")
ax.legend()
plt.show()
