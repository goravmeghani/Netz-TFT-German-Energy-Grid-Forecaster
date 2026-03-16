"""
forecast_tomorrow.py — Backend logic for Netz-AI Tomorrow's Forecast.

Strategy:
  1. Check if netz_ai_ready.parquet already covers the last 192 hours.
  2. If not, fetch missing data from SMARD + Open-Meteo APIs.
  3. Append the new data to netz_ai_ready.parquet so the dataset grows over time.
  4. Return the 192-row prediction window for the model.
"""

import pandas as pd
import numpy as np
import requests
import time
import joblib
import os
from datetime import datetime, timedelta

# ─── Path Configuration (works before & after restructuring) ─────────────────
DATA_DIR = "data" if os.path.isdir("data") else "."
PARQUET_PATH = os.path.join(DATA_DIR, "netz_ai_ready.parquet")
SCALER_PATH = os.path.join(DATA_DIR, "netz_ai_scaler.pkl")

# --- SMARD API Filter IDs (mirrors master_harvester) ---
SMARD_FILTERS = {
    "410": "Consumption_Total_MW",
    "4067": "Gen_Wind_Onshore_MW",
    "1225": "Gen_Wind_Offshore_MW",
    "4068": "Gen_Solar_MW",
    "1226": "Gen_Hydro_MW",
    "4066": "Gen_Biomass_MW",
    "4070": "Storage_Gen_Pumped_MW",
    "4387": "Storage_Cons_Pumped_MW",
    "123": "Forecast_Wind_Onshore_MW",
    "3791": "Forecast_Wind_Offshore_MW",
    "125": "Forecast_Solar_MW",
    "5097": "Forecast_Wind_Solar_MW",
    "4359": "Residual_Load_MW",
    "4169": "Market_Price_EUR",
}


# ─── Low-Level API Helpers ───────────────────────────────────────────────────

def fetch_smard_series(filter_id, label, start_dt, end_dt):
    """Fetch a single hourly data series from the SMARD API."""
    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000)

    idx_url = f"https://www.smard.de/app/chart_data/{filter_id}/DE/index_quarterhour.json"
    idx_res = requests.get(idx_url, timeout=15)
    all_ts = idx_res.json()["timestamps"]
    target_ts = [ts for ts in all_ts if (start_ms - 7 * 86400000) <= ts <= end_ms]

    all_data = []
    for ts in target_ts:
        url = f"https://www.smard.de/app/chart_data/{filter_id}/DE/{filter_id}_DE_quarterhour_{ts}.json"
        res = requests.get(url, timeout=15)
        if res.status_code == 200:
            for point in res.json().get("series", []):
                if point[1] is not None and start_ms <= point[0] <= end_ms:
                    all_data.append(point)
        time.sleep(0.2)

    if not all_data:
        return None
    result = pd.DataFrame(all_data, columns=["Timestamp", label])
    result["Timestamp"] = pd.to_datetime(result["Timestamp"], unit="ms")
    return result.set_index("Timestamp").resample("1h").mean()


def fetch_weather(start_dt, end_dt):
    """Fetch weather data from Open-Meteo archive API."""
    s = start_dt.strftime("%Y-%m-%d")
    e = end_dt.strftime("%Y-%m-%d")
    url = (
        f"https://archive-api.open-meteo.com/v1/archive?latitude=50.11&longitude=8.68"
        f"&start_date={s}&end_date={e}"
        f"&hourly=temperature_2m,wind_speed_100m,direct_radiation&timezone=GMT"
    )
    res = requests.get(url, timeout=15)
    h = res.json()["hourly"]
    return pd.DataFrame({
        "Timestamp": pd.to_datetime(h["time"]),
        "Temp_C": h["temperature_2m"],
        "Wind_Speed_100m": h["wind_speed_100m"],
        "Solar_Radiation": h["direct_radiation"],
    }).set_index("Timestamp")


# ─── Core Pipeline ───────────────────────────────────────────────────────────

def _fetch_raw_live_data(fetch_start, fetch_end, progress_callback=None):
    """Fetch all SMARD grid + weather series and merge into one raw DataFrame."""
    grid_dfs = []
    total = len(SMARD_FILTERS)

    for i, (fid, label) in enumerate(SMARD_FILTERS.items()):
        if progress_callback:
            progress_callback((i + 1) / (total + 1), f"Fetching {label}...")
        series = fetch_smard_series(fid, label, fetch_start, fetch_end)
        if series is None or series.empty:
            return None
        grid_dfs.append(series)

    if progress_callback:
        progress_callback(total / (total + 1), "Fetching weather data...")
    weather = fetch_weather(fetch_start, fetch_end)
    if weather is None or weather.empty:
        return None

    raw = pd.concat(grid_dfs + [weather], axis=1).ffill().bfill().dropna()
    return raw


def _engineer_and_scale(raw_df, last_time_idx, scaler):
    """Add time features, scale, and prepare for the model."""
    df = raw_df.copy()
    df["time_idx"] = np.arange(last_time_idx + 1, last_time_idx + 1 + len(df))
    df["hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24)
    df["month_sin"] = np.sin(2 * np.pi * (df.index.month - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (df.index.month - 1) / 12)

    # Scale using the saved training scaler
    scale_cols = list(scaler.feature_names_in_)
    df[scale_cols] = scaler.transform(df[scale_cols])

    df["group"] = "Germany_Grid"
    df["time_idx"] = df["time_idx"].astype(int)
    df["group"] = df["group"].astype(str)
    return df


def _append_to_dataset(new_scaled_df):
    """Append new rows to the parquet dataset, avoiding duplicates."""
    existing = pd.read_parquet(PARQUET_PATH)
    existing_end = existing.index.max()

    # Only keep rows that are actually new
    new_rows = new_scaled_df[new_scaled_df.index > existing_end]
    if new_rows.empty:
        return existing

    # Align columns (new data may not have Gen_Other_Renewables_MW etc.)
    for col in existing.columns:
        if col not in new_rows.columns:
            new_rows[col] = 0
    new_rows = new_rows[existing.columns]

    updated = pd.concat([existing, new_rows])
    updated.to_parquet(PARQUET_PATH)
    return updated


# ─── Public API (called by app.py) ──────────────────────────────────────────

def get_tomorrow_forecast_window(df, scaler, progress_callback=None):
    """
    Build a 192-row prediction window for tomorrow's forecast.

    Strategy:
      1. Check if the dataset already covers the last 192 hours → use directly.
      2. If not, fetch missing hours from SMARD + Open-Meteo APIs.
      3. Append fetched data to the parquet file so it's available next time.
      4. Return (window_df, data_source_label, target_date).
    """
    now = datetime.now().replace(minute=0, second=0, microsecond=0)
    tomorrow = (now + timedelta(days=1)).date()
    needed_start = now - timedelta(hours=191)
    dataset_end = df.index.max()

    # --- Path 1: Dataset already has enough recent data ---
    if pd.Timestamp(dataset_end) >= pd.Timestamp(needed_start):
        available = df[df.index <= pd.Timestamp(now)]
        if len(available) >= 192:
            window = available.tail(192).copy()
            return window, "📂 Dataset (already up-to-date)", tomorrow

    # --- Path 2: Fetch missing data, append to dataset, then use it ---
    try:
        # Fetch from the day after the dataset ends through now
        fetch_start = pd.Timestamp(dataset_end) + timedelta(hours=1)
        fetch_end = now

        if progress_callback:
            progress_callback(0, "Checking for new data from SMARD API...")

        raw = _fetch_raw_live_data(fetch_start.to_pydatetime(), fetch_end, progress_callback)
        if raw is not None and not raw.empty:
            last_idx = int(df["time_idx"].max())
            new_scaled = _engineer_and_scale(raw, last_idx, scaler)

            # Append to the parquet so dataset grows permanently
            updated_df = _append_to_dataset(new_scaled)

            # Prepare the group/type columns for the merged dataset
            updated_df["group"] = "Germany_Grid"
            updated_df["group"] = updated_df["group"].astype(str)
            updated_df["time_idx"] = updated_df["time_idx"].astype(int)

            available = updated_df[updated_df.index <= pd.Timestamp(now)]
            if len(available) >= 192:
                window = available.tail(192).copy()
                return window, "🌐 Live API → appended to dataset", tomorrow
    except Exception:
        pass

    # --- Path 3: Fallback — use the latest 192 rows we have ---
    window = df.tail(192).copy()
    fallback_date = (pd.Timestamp(dataset_end) + timedelta(days=1)).date()
    return window, "📂 Dataset (latest available — fallback)", fallback_date


def run_forecast(model, window_df, scaler):
    """
    Run the TFT on a 192-row window and return unscaled results.

    Returns dict with keys: p10, p50, p90 (all in MW, numpy arrays).
    """
    predictions = model.predict(window_df, mode="quantiles", return_x=True)
    ai_p10 = predictions.output[0, :, 0].cpu().numpy()
    ai_p50 = predictions.output[0, :, 1].cpu().numpy()
    ai_p90 = predictions.output[0, :, 2].cpu().numpy()

    return {
        "p10": unscale_target(ai_p10, scaler),
        "p50": unscale_target(ai_p50, scaler),
        "p90": unscale_target(ai_p90, scaler),
    }


def run_interpretation(model, window_df):
    """Run raw prediction + interpretation for XAI charts."""
    raw_preds = model.predict(window_df, mode="raw", return_x=True)
    interpretation = model.interpret_output(raw_preds.output, reduction="sum")
    return model.plot_interpretation(interpretation)


def unscale_target(scaled_array, scaler):
    """Reverse StandardScaler for the Residual_Load_MW column."""
    dummy = pd.DataFrame(0, index=range(len(scaled_array)), columns=scaler.feature_names_in_)
    dummy["Residual_Load_MW"] = scaled_array
    return scaler.inverse_transform(dummy)[:, dummy.columns.get_loc("Residual_Load_MW")]
