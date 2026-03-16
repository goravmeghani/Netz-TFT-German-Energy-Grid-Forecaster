import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import glob
import os
from datetime import datetime, timedelta
from pytorch_forecasting import TemporalFusionTransformer

from forecast_tomorrow import (
    get_tomorrow_forecast_window,
    run_forecast,
    run_interpretation,
    unscale_target,
)

# ─── Path Configuration (works before & after restructuring) ─────────────────
DATA_DIR = "data" if os.path.isdir("data") else "."
MODELS_CKPT = os.path.join("models", "lightning_logs") if os.path.isdir("models") else "lightning_logs"

# ─── Page Configuration ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="Netz-AI | Grid Forecast",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom Styling ──────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main .block-container { padding-top: 1.5rem; max-width: 1200px; }
    div[data-testid="stMetric"] {
        background: rgba(28, 131, 225, 0.1);
        border: 1px solid rgba(28, 131, 225, 0.2);
        border-radius: 10px;
        padding: 12px 16px;
    }
    div[data-testid="stMetric"] label { font-size: 0.85rem !important; }
    .stTabs [data-baseweb="tab-list"] { gap: 4px; }
    .stTabs [data-baseweb="tab"] { border-radius: 8px 8px 0 0; }
    div[data-testid="stExpander"] { border-radius: 10px; }
    h1 { padding-bottom: 0 !important; }
</style>
""", unsafe_allow_html=True)

# ─── Header ──────────────────────────────────────────────────────────────────
st.title("⚡ Netz-AI")
st.caption("Germany Power Grid Forecaster — Powered by Temporal Fusion Transformer")
st.divider()

# ─── Model & Data Loading ───────────────────────────────────────────────────
@st.cache_resource
def load_model_and_scaler():
    ckpt_pattern = os.path.join(MODELS_CKPT, "**", "*.ckpt")
    list_of_files = glob.glob(ckpt_pattern, recursive=True)
    if not list_of_files:
        return None, None
    latest_checkpoint = max(list_of_files, key=os.path.getctime)
    model = TemporalFusionTransformer.load_from_checkpoint(latest_checkpoint)
    model.eval()
    scaler = joblib.load(os.path.join(DATA_DIR, "netz_ai_scaler.pkl"))
    return model, scaler

@st.cache_data
def load_data():
    df = pd.read_parquet(os.path.join(DATA_DIR, "netz_ai_ready.parquet"))
    df["group"] = "Germany_Grid"
    df["group"] = df["group"].astype(str)
    df["time_idx"] = df["time_idx"].astype(int)
    return df

with st.spinner("Loading model and dataset..."):
    best_tft, scaler = load_model_and_scaler()
    df = load_data()

if best_tft is None or scaler is None:
    st.error("❌ Could not load model. Ensure `lightning_logs/` contains `.ckpt` checkpoint files.")
    st.stop()

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Dashboard")
    st.divider()

    st.subheader("📊 Dataset")
    ds_start = df.index.min().strftime("%b %d, %Y")
    ds_end = df.index.max().strftime("%b %d, %Y")
    st.caption(f"**{len(df):,}** hourly records")
    st.caption(f"📅 {ds_start} → {ds_end}")
    st.caption(f"🎯 Target: Residual Load (MW)")
    st.caption(f"🧮 {len(df.columns) - 2} input features")

    st.divider()

    st.subheader("🧠 Model")
    st.caption("Temporal Fusion Transformer")
    st.caption("Encoder: 168h (7 days)")
    st.caption("Decoder: 24h (1 day ahead)")
    st.caption("Output: P10 / P50 / P90 quantiles")

    st.divider()
    st.caption("Built with ❤️ using PyTorch & Streamlit")

# ─── Main Tabs ───────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["🔮 Tomorrow's Forecast", "🧪 Historical Explorer"])

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1 — TOMORROW'S FORECAST
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    now = datetime.now()
    tomorrow_label = (now + timedelta(days=1)).strftime("%A, %B %d")

    col_date, col_btn = st.columns([3, 2])
    with col_date:
        st.markdown(f"### 📅 Forecasting for **{tomorrow_label}**")
        st.caption(f"Data as of {now.strftime('%B %d, %Y at %H:%M')}")
    with col_btn:
        run_tomorrow = st.button(
            "⚡ Generate Forecast",
            type="primary",
            use_container_width=True,
            help="Checks dataset coverage, fetches live API data if needed, then predicts."
        )

    st.divider()

    if run_tomorrow:
        # Progress callback wired to Streamlit
        progress_bar = st.progress(0, text="Analyzing data sources...")
        def _progress(frac, msg):
            progress_bar.progress(min(frac, 1.0), text=msg)

        with st.spinner("Preparing prediction window..."):
            prediction_window, data_source, target_date = get_tomorrow_forecast_window(
                df, scaler, progress_callback=_progress
            )
        progress_bar.empty()

        if "appended" in data_source:
            load_data.clear()

        st.success(f"✅ **{data_source}**  •  Predicting **{target_date}**")

        with st.spinner("Running Temporal Fusion Transformer..."):
            result = run_forecast(best_tft, prediction_window, scaler)
            ai_p10_mw, ai_p50_mw, ai_p90_mw = result["p10"], result["p50"], result["p90"]

        # ── Metrics ──
        st.markdown("#### Key Predictions")
        peak_hour = int(ai_p50_mw.argmax()) + 1
        min_hour = int(ai_p50_mw.argmin()) + 1

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("📈 Peak Load", f"{ai_p50_mw.max():,.0f} MW", f"{peak_hour:02d}:00")
        m2.metric("📉 Minimum", f"{ai_p50_mw.min():,.0f} MW", f"{min_hour:02d}:00")
        m3.metric("📊 Daily Average", f"{ai_p50_mw.mean():,.0f} MW")
        m4.metric("📐 Uncertainty", f"±{(ai_p90_mw - ai_p10_mw).mean() / 2:,.0f} MW")

        st.markdown("")

        # ── Forecast Chart ──
        st.markdown(f"#### Hourly Residual Load — {target_date}")
        fig, ax = plt.subplots(figsize=(14, 5.5))
        hours = np.arange(1, 25)
        hour_labels = [f"{h:02d}:00" for h in hours]

        ax.fill_between(hours, ai_p10_mw, ai_p90_mw,
                         color="#4A90D9", alpha=0.12, label="80% Confidence (P10–P90)")
        ax.plot(hours, ai_p10_mw, color="#4A90D9", alpha=0.25, linestyle=":", linewidth=1)
        ax.plot(hours, ai_p90_mw, color="#4A90D9", alpha=0.25, linestyle=":", linewidth=1)
        ax.plot(hours, ai_p50_mw, color="#1B6EC2", linewidth=2.5,
                marker="o", markersize=6, markerfacecolor="white",
                markeredgewidth=2, markeredgecolor="#1B6EC2",
                label="AI Forecast (Median)", zorder=5)

        # Annotate peak and trough
        ax.annotate(f"Peak\n{ai_p50_mw.max():,.0f} MW",
                    xy=(peak_hour, ai_p50_mw.max()),
                    xytext=(peak_hour + 1.5, ai_p50_mw.max() + 300),
                    fontsize=9, fontweight="bold", color="#c0392b",
                    arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2))
        ax.annotate(f"Min\n{ai_p50_mw.min():,.0f} MW",
                    xy=(min_hour, ai_p50_mw.min()),
                    xytext=(min_hour + 1.5, ai_p50_mw.min() - 400),
                    fontsize=9, fontweight="bold", color="#27ae60",
                    arrowprops=dict(arrowstyle="->", color="#27ae60", lw=1.2))

        ax.set_xlabel("Hour of Day", fontsize=11)
        ax.set_ylabel("Residual Load (MW)", fontsize=11)
        ax.set_xticks(hours)
        ax.set_xticklabels(hour_labels, rotation=45, ha="right", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="upper right", fontsize=10, framealpha=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)

        # ── Hourly Table ──
        with st.expander("📋 Hourly Breakdown Table"):
            hourly_df = pd.DataFrame({
                "Hour": hour_labels,
                "Low (P10)": [f"{v:,.1f}" for v in ai_p10_mw],
                "Forecast (P50)": [f"{v:,.1f}" for v in ai_p50_mw],
                "High (P90)": [f"{v:,.1f}" for v in ai_p90_mw],
                "Range": [f"±{(h - l) / 2:,.0f}" for h, l in zip(ai_p90_mw, ai_p10_mw)],
            })
            st.dataframe(hourly_df, use_container_width=True, hide_index=True)

        # ── Explainable AI ──
        with st.expander("🧠 Explainable AI — Variable Importance", expanded=True):
            st.caption("Which variables influenced this forecast the most?")
            figs_xai = run_interpretation(best_tft, prediction_window)
            xai1, xai2 = st.columns(2)
            with xai1:
                st.markdown("**Past (Encoder)**")
                st.pyplot(figs_xai["encoder_variables"])
            with xai2:
                st.markdown("**Future (Decoder)**")
                st.pyplot(figs_xai["decoder_variables"])
    else:
        # Placeholder when no forecast generated yet
        st.markdown("")
        st.info("👆 Click **Generate Forecast** to predict tomorrow's grid load using the latest available data.")

        with st.expander("📊 Quick Dataset Preview"):
            st.dataframe(df.tail(24), use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 2 — HISTORICAL EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### 🧪 Backtest on Historical Data")
    st.caption("Slide to any point in the dataset to compare the AI forecast against actual ground truth.")

    max_start_idx = len(df) - 192

    col_slider, col_info = st.columns([4, 1])
    with col_slider:
        start_idx = st.slider(
            "Dataset Position",
            min_value=0,
            max_value=max_start_idx,
            value=max_start_idx - 500,
            help="The model uses 168h of context (encoder) to predict the next 24h (decoder)."
        )
    with col_info:
        window_start = df.index[start_idx]
        st.metric("Window Start", window_start.strftime("%b %d, %Y"))

    run_backtest = st.button("🧪 Run Backtest", use_container_width=True)

    if run_backtest:
        test_window = df.iloc[start_idx : start_idx + 192].copy()

        with st.spinner("Running model on historical window..."):
            predictions = best_tft.predict(test_window, mode="quantiles", return_y=True, return_x=True)
            ai_p10 = predictions.output[0, :, 0].cpu().numpy()
            ai_p50 = predictions.output[0, :, 1].cpu().numpy()
            ai_p90 = predictions.output[0, :, 2].cpu().numpy()
            actuals_scaled = predictions.y[0][0].cpu().numpy()
            ai_p10_mw = unscale_target(ai_p10, scaler)
            ai_p50_mw = unscale_target(ai_p50, scaler)
            ai_p90_mw = unscale_target(ai_p90, scaler)
            actuals_mw = unscale_target(actuals_scaled, scaler)

        # ── Accuracy Metrics ──
        mae = np.mean(np.abs(actuals_mw - ai_p50_mw))
        rmse = np.sqrt(np.mean((actuals_mw - ai_p50_mw) ** 2))
        mape = np.mean(np.abs((actuals_mw - ai_p50_mw) / actuals_mw)) * 100
        coverage = np.mean((actuals_mw >= ai_p10_mw) & (actuals_mw <= ai_p90_mw)) * 100

        e1, e2, e3, e4 = st.columns(4)
        e1.metric("MAE", f"{mae:,.0f} MW")
        e2.metric("RMSE", f"{rmse:,.0f} MW")
        e3.metric("MAPE", f"{mape:.1f}%")
        e4.metric("CI Coverage", f"{coverage:.0f}%", "of actuals in P10–P90")

        # ── Chart ──
        st.markdown("#### Forecast vs Actual")
        fig, ax = plt.subplots(figsize=(14, 5.5))
        hours = np.arange(1, 25)

        ax.fill_between(hours, ai_p10_mw, ai_p90_mw,
                         color="#4A90D9", alpha=0.12, label="Confidence (P10–P90)")
        ax.plot(hours, actuals_mw, color="#2c3e50", linewidth=2.2,
                marker="o", markersize=6, label="Actual", zorder=5)
        ax.plot(hours, ai_p50_mw, color="#1B6EC2", linewidth=2,
                marker="x", markersize=7, linestyle="--", label="AI Forecast (P50)", zorder=4)

        ax.set_xlabel("Forecast Horizon (Hours)", fontsize=11)
        ax.set_ylabel("Residual Load (MW)", fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(fontsize=10, framealpha=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)

        # ── XAI ──
        with st.expander("🧠 Variable Importance"):
            figs_xai = run_interpretation(best_tft, test_window)
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Encoder Variables**")
                st.pyplot(figs_xai["encoder_variables"])
            with col2:
                st.markdown("**Decoder Variables**")
                st.pyplot(figs_xai["decoder_variables"])