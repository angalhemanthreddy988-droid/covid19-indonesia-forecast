"""
app.py — Flask web application for COVID-19 Indonesia Case Forecasting
========================================================================
Milestone 3 Deployment · CMP-L016 Deep Learning Applications
Student: Angal Hemanth Reddy (A00088732)

This Flask application loads the trained model artefacts and serves
an interactive web interface with four pages:
  1. Single-day forecast — pick a date and get a 7-day-ahead prediction
  2. Rolling forecast — view all predictions on the new-data block
  3. Analysis — error diagnostics, baselines, and key findings
  4. About — technical details and deployment guide

To run:
    python app.py

Then open http://localhost:5000 in your browser.
"""

import io, json, os, base64
from types import SimpleNamespace

import joblib
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server use
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, flash

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────
ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), 'artifacts')

app = Flask(__name__)
app.secret_key = 'covid19-milestone3-secret-key'

# ──────────────────────────────────────────────────────────────
# Load artefacts at startup
# ──────────────────────────────────────────────────────────────
def load_artifacts():
    """Load model, scalers, config, and data from the artefacts folder."""
    model  = joblib.load(os.path.join(ARTIFACT_DIR, 'model.pkl'))
    fscale = joblib.load(os.path.join(ARTIFACT_DIR, 'feature_scaler.pkl'))
    tscale = joblib.load(os.path.join(ARTIFACT_DIR, 'target_scaler.pkl'))

    with open(os.path.join(ARTIFACT_DIR, 'config.json')) as f:
        config_dict = json.load(f)

    # Convert nested dicts to SimpleNamespace for easy template access
    config = json.loads(
        json.dumps(config_dict),
        object_hook=lambda d: SimpleNamespace(**d)
    )

    df = pd.read_csv(
        os.path.join(ARTIFACT_DIR, 'preprocessed_national.csv'),
        parse_dates=['Date']
    )

    rolling = pd.read_csv(
        os.path.join(ARTIFACT_DIR, 'rolling_forecasts.csv')
    )

    return model, fscale, tscale, config, config_dict, df, rolling


print("Loading model artefacts...")
MODEL, FSCALE, TSCALE, CONFIG, CONFIG_DICT, DF_HIST, ROLLING_DF = load_artifacts()
print(f"  ✓ Model loaded ({len(DF_HIST)} rows of history)")
print(f"  ✓ {len(ROLLING_DF)} pre-computed rolling forecasts")


# ──────────────────────────────────────────────────────────────
# Forecast function
# ──────────────────────────────────────────────────────────────
def single_forecast(origin_date_str):
    """
    Generate a 7-day-ahead forecast from the given origin date.

    Parameters
    ----------
    origin_date_str : str
        Date string in 'YYYY-MM-DD' format.

    Returns
    -------
    dict or None
        Dictionary with origin_date, target_date, predicted, actual,
        abs_error, pct_error, and plot_url (base64-encoded PNG).
    """
    origin = pd.Timestamp(origin_date_str)
    feature_cols = CONFIG_DICT['feature_cols']
    horizon = CONFIG_DICT['horizon']

    # Get the row at the origin date
    origin_row = DF_HIST[DF_HIST['Date'] == origin]
    if origin_row.empty:
        return None

    origin_idx = origin_row.index[0]

    # Scale the features of this single row
    X_row = FSCALE.transform(origin_row[feature_cols]).astype(np.float32)

    # Predict
    y_scaled = MODEL.predict(X_row).flatten()
    y_hat = float(np.maximum(
        TSCALE.inverse_transform(y_scaled.reshape(-1, 1))[0, 0], 0
    ))

    target_date = origin + pd.Timedelta(days=horizon)

    # Get actual if available
    actual_row = DF_HIST[DF_HIST['Date'] == target_date]
    actual = float(actual_row[CONFIG_DICT['target']].iloc[0]) if not actual_row.empty else None

    # Calculate errors
    abs_error = abs(y_hat - actual) if actual is not None else None
    pct_error = (abs_error / max(actual, 1) * 100) if actual is not None else None

    # Generate plot
    # Show 30 days of history + the forecast point
    lookback = CONFIG_DICT['lookback']
    start_idx = max(0, origin_idx - lookback)
    window = DF_HIST.iloc[start_idx:origin_idx + 1]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(window['Date'], window[CONFIG_DICT['target']],
            label='Historic (input window)', color='#2980b9', lw=2)
    ax.scatter([target_date], [y_hat], s=160, color='#e74c3c',
               zorder=5, label=f'Forecast: {y_hat:,.0f}')
    if actual is not None:
        ax.scatter([target_date], [actual], s=160, marker='x',
                   color='black', zorder=5, label=f'Actual: {actual:,.0f}')
    ax.axvline(origin, color='grey', ls=':', lw=1.2, label='Origin')
    ax.set_title(f'Forecast for {target_date.date()} (7 days after {origin.date()})',
                 fontweight='bold', fontsize=12)
    ax.set_ylabel('New Cases (smoothed)')
    ax.legend(fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    plt.xticks(rotation=30)
    plt.tight_layout()

    # Convert plot to base64 for embedding in HTML
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=120, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    plot_url = 'data:image/png;base64,' + base64.b64encode(buf.read()).decode()

    return {
        'origin_date': str(origin.date()),
        'target_date': str(target_date.date()),
        'predicted': y_hat,
        'actual': actual,
        'abs_error': abs_error,
        'pct_error': pct_error,
        'plot_url': plot_url,
    }


# ──────────────────────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────────────────────
@app.route('/', methods=['GET', 'POST'])
def home():
    """Single-day forecast page."""
    lookback = CONFIG_DICT['lookback']
    horizon  = CONFIG_DICT['horizon']

    # Calculate valid date range
    min_date = str(DF_HIST['Date'].iloc[lookback].date())
    max_date = str(DF_HIST['Date'].iloc[-horizon - 1].date())
    default_date = str(DF_HIST['Date'].iloc[-horizon - 1].date())

    result = None
    origin_date = None

    if request.method == 'POST':
        origin_date = request.form.get('origin_date')
        if origin_date:
            result = single_forecast(origin_date)
            if result is None:
                flash('No data available for that date. Please pick a date from the dataset.', 'error')
        else:
            flash('Please select a date.', 'error')

    return render_template('home.html',
                           active='home',
                           config=CONFIG,
                           min_date=min_date,
                           max_date=max_date,
                           default_date=default_date,
                           origin_date=origin_date,
                           result=result)


@app.route('/rolling')
def rolling():
    """Rolling forecast page showing all pre-computed predictions."""
    forecasts = ROLLING_DF.to_dict('records')
    metrics = CONFIG.test_metrics
    return render_template('rolling.html',
                           active='rolling',
                           config=CONFIG,
                           forecasts=forecasts,
                           metrics=metrics)


@app.route('/analysis')
def analysis():
    """Analysis page with error diagnostics and baseline comparisons."""
    return render_template('analysis.html',
                           active='analysis',
                           config=CONFIG)


@app.route('/about')
def about():
    """About page with technical details and deployment guide."""
    return render_template('about.html',
                           active='about',
                           config=CONFIG)


# ──────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n" + "=" * 55)
    print("  COVID-19 Indonesia Forecast — Web Application")
    print("  Milestone 3 · CMP-L016 Deep Learning Applications")
    print("=" * 55)
    print(f"\n  Starting server at http://localhost:5000")
    print(f"  Press Ctrl+C to stop\n")
    app.run(host='0.0.0.0', port=5000, debug=False)
