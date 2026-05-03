"""
train_model.py — Preprocess data + train forecasting model + save deployment artefacts
COVID-19 Indonesia Case Forecasting — Milestone 3
Student: Angal Hemanth Reddy (A00088732)

This script:
  1. Loads and preprocesses the COVID-19 Indonesia time series
  2. Engineers 22 features (calendar, lag, rolling, epidemiological rates)
  3. Splits into 85% train+val / 15% new-data
  4. Trains a GradientBoosting model (sklearn stand-in for the GRU)
  5. Evaluates on the new-data block vs naïve baselines
  6. Saves all artefacts for the Flask web application

NOTE: The full project uses a 2-layer stacked GRU (TensorFlow/Keras).
      This sklearn model is used for the live web deployment demo.
      The GRU notebook (Hemanth_Milestone3.ipynb) should be run on Colab
      for the full deep-learning results.
"""

import os, json, joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ──────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────
SEED = 42
LOOKBACK = 30
HORIZON  = 7
TARGET   = 'New Cases Smoothed'
DATA_PATH = '/mnt/user-data/uploads/covid_19_indonesia_time_series_all.csv'
OUT_DIR   = '/home/claude/webapp/artifacts'
PLOT_DIR  = '/home/claude/webapp/static'
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

np.random.seed(SEED)

# ──────────────────────────────────────────────────────────────
# 1. Load & preprocess
# ──────────────────────────────────────────────────────────────
print("=" * 60)
print("  STEP 1: Loading & preprocessing data")
print("=" * 60)

df_raw = pd.read_csv(DATA_PATH)
df = df_raw[df_raw['Location'] == 'Indonesia'].copy()
df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%Y', errors='coerce')
df = df.sort_values('Date').reset_index(drop=True)

keep = ['Date', 'New Cases', 'New Deaths', 'New Recovered',
        'New Active Cases', 'Total Cases', 'Total Deaths',
        'Total Recovered', 'Total Active Cases']
df = df[keep]

# Winsorise at 99th percentile
cap = df['New Cases'].quantile(0.99)
df['New Cases'] = df['New Cases'].clip(upper=cap)

# 7-day rolling smoothing
df['New Cases Smoothed'] = df['New Cases'].rolling(7, min_periods=1).mean()

print(f"  National rows : {len(df)}")
print(f"  Date range    : {df['Date'].min().date()} → {df['Date'].max().date()}")

# ──────────────────────────────────────────────────────────────
# 2. Feature engineering
# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  STEP 2: Feature engineering (22 features)")
print("=" * 60)

# Calendar features
df['DayOfWeek']  = df['Date'].dt.dayofweek
df['DayOfMonth'] = df['Date'].dt.day
df['Month']      = df['Date'].dt.month
df['WeekOfYear'] = df['Date'].dt.isocalendar().week.astype(int)
df['IsWeekend']  = (df['DayOfWeek'] >= 5).astype(int)

# Lag features
for lag in [1, 3, 7, 14]:
    df[f'Lag_{lag}d'] = df[TARGET].shift(lag)

# Rolling statistics
for win in [7, 14]:
    df[f'Roll_Mean_{win}d'] = df[TARGET].shift(1).rolling(win).mean()
    df[f'Roll_Std_{win}d']  = df[TARGET].shift(1).rolling(win).std()
    df[f'Roll_Max_{win}d']  = df[TARGET].shift(1).rolling(win).max()

# Epidemiological rates
df['CFR']          = df['Total Deaths'] / df['Total Cases'].replace(0, np.nan)
df['RecoveryRate'] = df['Total Recovered'] / df['Total Cases'].replace(0, np.nan)
df['Active_Share'] = df['Total Active Cases'] / df['Total Cases'].replace(0, np.nan)
df['Deaths_Lag7']  = df['New Deaths'].shift(7)

df = df.dropna().reset_index(drop=True)

feature_cols = [c for c in df.columns
                if c not in ['Date', TARGET, 'New Cases', 'Location']]

print(f"  Final rows    : {len(df)}")
print(f"  Features ({len(feature_cols)}):")
for f in feature_cols:
    print(f"    • {f}")

# ──────────────────────────────────────────────────────────────
# 3. Chronological split
# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  STEP 3: Chronological train/new-data split")
print("=" * 60)

n = len(df)
n_tv = int(n * 0.85)

df_tv  = df.iloc[:n_tv].copy()
df_new = df.iloc[n_tv:].copy()

print(f"  Train+Val : {len(df_tv):4d} rows  ({df_tv['Date'].min().date()} → {df_tv['Date'].max().date()})")
print(f"  NEW data  : {len(df_new):4d} rows  ({df_new['Date'].min().date()} → {df_new['Date'].max().date()})")

# ──────────────────────────────────────────────────────────────
# 4. Scale & build tabular dataset for the model
# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  STEP 4: Scaling and building supervised dataset")
print("=" * 60)

feature_scaler = MinMaxScaler()
target_scaler  = MinMaxScaler()

X_tv = feature_scaler.fit_transform(df_tv[feature_cols])
y_tv = target_scaler.fit_transform(df_tv[[TARGET]])

# For tabular model: use features at the forecast origin row (t),
# predicting y at (t + horizon). The lag/rolling features already
# encode multi-day history, so we don't need to flatten windows.
def make_tabular(X, y, horizon=HORIZON):
    Xs, ys = [], []
    for i in range(len(X) - horizon):
        Xs.append(X[i])
        ys.append(y[i + horizon, 0])
    return np.array(Xs), np.array(ys)

X_tv_tab, y_tv_tab = make_tabular(X_tv, y_tv)

# Internal split for validation
split = int(len(X_tv_tab) * 0.85)
X_train, X_val = X_tv_tab[:split], X_tv_tab[split:]
y_train, y_val = y_tv_tab[:split], y_tv_tab[split:]

print(f"  X_train : {X_train.shape}")
print(f"  X_val   : {X_val.shape}")

# ──────────────────────────────────────────────────────────────
# 5. Train GradientBoosting model
# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  STEP 5: Training GradientBoosting model")
print("=" * 60)

model = GradientBoostingRegressor(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    random_state=SEED,
    verbose=0,
)
model.fit(X_train, y_train)

# Validation score
y_val_pred = model.predict(X_val)
y_val_true = target_scaler.inverse_transform(y_val.reshape(-1, 1)).flatten()
y_val_hat  = target_scaler.inverse_transform(y_val_pred.reshape(-1, 1)).flatten()
y_val_hat  = np.maximum(y_val_hat, 0)

val_mae = mean_absolute_error(y_val_true, y_val_hat)
print(f"  Validation MAE : {val_mae:,.0f}")

# ──────────────────────────────────────────────────────────────
# 6. Evaluate on the NEW-data block
# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  STEP 6: Testing on NEW (unseen) data block")
print("=" * 60)

# Need warm-up context from the end of train+val
df_new_ctx = df_new.copy()  # no warm-up needed for single-row approach

X_new_all = feature_scaler.transform(df_new_ctx[feature_cols])
y_new_all = target_scaler.transform(df_new_ctx[[TARGET]])
X_new_tab, y_new_tab = make_tabular(X_new_all, y_new_all)

y_new_pred = model.predict(X_new_tab)
y_true = target_scaler.inverse_transform(y_new_tab.reshape(-1, 1)).flatten()
y_pred = np.maximum(target_scaler.inverse_transform(y_new_pred.reshape(-1, 1)).flatten(), 0)

mae  = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mape = np.mean(np.abs(y_true - y_pred) / np.maximum(y_true, 1)) * 100
r2   = r2_score(y_true, y_pred)

print(f"\n  ┌──────────────────────────────────────┐")
print(f"  │  MODEL PERFORMANCE — NEW DATA BLOCK  │")
print(f"  ├──────────────────────────────────────┤")
print(f"  │  MAE  : {mae:>10,.0f}                  │")
print(f"  │  RMSE : {rmse:>10,.0f}                  │")
print(f"  │  MAPE : {mape:>10.2f}%                 │")
print(f"  │  R²   : {r2:>10.4f}                  │")
print(f"  └──────────────────────────────────────┘")

# ── Baselines ──
true_series = df_new_ctx[TARGET].values

def shifted_baseline(shift):
    preds, trues = [], []
    for i in range(len(X_new_tab)):
        t_idx = HORIZON + i
        src_idx = t_idx - shift
        if src_idx < 0:
            continue
        preds.append(true_series[src_idx])
        trues.append(true_series[t_idx])
    return np.asarray(trues), np.asarray(preds)

def metrics(y_t, y_p, name):
    return dict(
        model=name,
        MAE=mean_absolute_error(y_t, y_p),
        RMSE=np.sqrt(mean_squared_error(y_t, y_p)),
        MAPE=np.mean(np.abs(y_t - y_p) / np.maximum(y_t, 1)) * 100,
        R2=r2_score(y_t, y_p),
    )

y_t7, y_p7   = shifted_baseline(7)
y_t14, y_p14 = shifted_baseline(14)

b7  = metrics(y_t7, y_p7, 'Naive (t-7)')
b14 = metrics(y_t14, y_p14, 'Naive (t-14)')

print("\n  Baselines:")
print(f"  Naïve (t-7)  → MAE: {b7['MAE']:>8,.0f}  RMSE: {b7['RMSE']:>8,.0f}  MAPE: {b7['MAPE']:>6.1f}%  R²: {b7['R2']:>7.3f}")
print(f"  Naïve (t-14) → MAE: {b14['MAE']:>8,.0f}  RMSE: {b14['RMSE']:>8,.0f}  MAPE: {b14['MAPE']:>6.1f}%  R²: {b14['R2']:>7.3f}")

# ──────────────────────────────────────────────────────────────
# 7. Generate plots
# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  STEP 7: Generating plots")
print("=" * 60)

dates_new = df_new_ctx['Date'].iloc[HORIZON:HORIZON + len(y_true)]

# Plot 1: Forecast vs actual on new data
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(dates_new, y_true, label='Actual', color='black', lw=2)
ax.plot(dates_new, y_pred, label='Model forecast', color='#2980b9', lw=1.7, ls='--')
ax.fill_between(dates_new, y_true, y_pred, alpha=0.15, color='#2980b9')
ax.set_title('7-day-ahead Forecast on NEW Data Block', fontweight='bold', fontsize=13)
ax.set_ylabel('New Cases (smoothed)')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
ax.legend()
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(f'{PLOT_DIR}/forecast_newdata.png', dpi=120, bbox_inches='tight')
plt.close()

# Plot 2: Residual diagnostics
residuals = y_true - y_pred
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].scatter(y_pred, residuals, alpha=0.55, color='#e74c3c', s=30)
axes[0].axhline(0, color='black', lw=1, ls='--')
axes[0].set_xlabel('Predicted'); axes[0].set_ylabel('Residual')
axes[0].set_title('Residuals vs Predicted', fontweight='bold')

axes[1].hist(residuals, bins=20, color='#e74c3c', alpha=0.75, edgecolor='white')
axes[1].axvline(0, color='black', lw=1, ls='--')
axes[1].set_xlabel('Residual'); axes[1].set_ylabel('Count')
axes[1].set_title('Residual Distribution', fontweight='bold')

ape = np.abs(residuals) / np.maximum(y_true, 1) * 100
axes[2].plot(dates_new, ape, color='#8e44ad', lw=1.4)
axes[2].axhline(np.mean(ape), color='black', ls='--', label=f'Mean={np.mean(ape):.1f}%')
axes[2].set_ylabel('APE (%)'); axes[2].legend()
axes[2].set_title('Daily Abs % Error', fontweight='bold')
axes[2].xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
for l in axes[2].get_xticklabels(): l.set_rotation(30)
plt.tight_layout()
plt.savefig(f'{PLOT_DIR}/error_diagnostics.png', dpi=120, bbox_inches='tight')
plt.close()

# Plot 3: Full time series with split
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(df_tv['Date'], df_tv[TARGET], label='Train+Val', color='#2980b9', lw=1.5)
ax.plot(df_new['Date'], df_new[TARGET], label='NEW data', color='#e74c3c', lw=1.8)
ax.set_title('Data Partition — Milestone 3', fontweight='bold')
ax.set_ylabel('New Cases (smoothed)')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.legend()
plt.xticks(rotation=30); plt.tight_layout()
plt.savefig(f'{PLOT_DIR}/data_partition.png', dpi=120, bbox_inches='tight')
plt.close()

# Plot 4: Bar comparison
models_names = ['Our Model', 'Naïve (t-7)', 'Naïve (t-14)']
maes  = [mae, b7['MAE'], b14['MAE']]
rmses = [rmse, b7['RMSE'], b14['RMSE']]
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
colors = ['#2980b9', '#95a5a6', '#bdc3c7']
axes[0].bar(models_names, maes, color=colors)
axes[0].set_title('MAE Comparison', fontweight='bold')
axes[0].set_ylabel('MAE')
axes[1].bar(models_names, rmses, color=colors)
axes[1].set_title('RMSE Comparison', fontweight='bold')
axes[1].set_ylabel('RMSE')
plt.tight_layout()
plt.savefig(f'{PLOT_DIR}/model_comparison.png', dpi=120, bbox_inches='tight')
plt.close()

print("  ✓ Saved 4 plots to static/")

# ──────────────────────────────────────────────────────────────
# 8. Save artefacts
# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  STEP 8: Saving deployment artefacts")
print("=" * 60)

joblib.dump(model, f'{OUT_DIR}/model.pkl')
joblib.dump(feature_scaler, f'{OUT_DIR}/feature_scaler.pkl')
joblib.dump(target_scaler, f'{OUT_DIR}/target_scaler.pkl')

# Save preprocessed data
df.to_csv(f'{OUT_DIR}/preprocessed_national.csv', index=False)

# Save configuration
config = {
    'target': TARGET,
    'feature_cols': feature_cols,
    'lookback': LOOKBACK,
    'horizon': HORIZON,
    'n_features': len(feature_cols),
    'train_end_date': str(df_tv['Date'].max().date()),
    'new_start_date': str(df_new['Date'].min().date()),
    'new_end_date': str(df_new['Date'].max().date()),
    'test_metrics': {
        'MAE': round(float(mae), 1),
        'RMSE': round(float(rmse), 1),
        'MAPE': round(float(mape), 2),
        'R2': round(float(r2), 4),
    },
    'baselines': {
        'naive_7': {k: round(float(v), 2) if isinstance(v, (float, np.floating)) else v for k, v in b7.items()},
        'naive_14': {k: round(float(v), 2) if isinstance(v, (float, np.floating)) else v for k, v in b14.items()},
    }
}
with open(f'{OUT_DIR}/config.json', 'w') as f:
    json.dump(config, f, indent=2)

# Pre-compute ALL rolling forecasts for the new-data block (for fast web serving)
rolling_results = []
for i in range(len(X_new_tab)):
    origin_date = df_new_ctx['Date'].iloc[i]
    target_date = df_new_ctx['Date'].iloc[i + HORIZON]
    rolling_results.append({
        'origin_date': str(origin_date.date()),
        'target_date': str(target_date.date()),
        'predicted': float(y_pred[i]),
        'actual': float(y_true[i]),
    })

pd.DataFrame(rolling_results).to_csv(f'{OUT_DIR}/rolling_forecasts.csv', index=False)

print("  ✓ Saved artefacts:")
for fname in sorted(os.listdir(OUT_DIR)):
    sz = os.path.getsize(f'{OUT_DIR}/{fname}') / 1024
    print(f"    {fname:<35} {sz:>8.1f} KB")

print("\n" + "=" * 60)
print("  ALL DONE — artefacts ready for Flask web app")
print("=" * 60)
