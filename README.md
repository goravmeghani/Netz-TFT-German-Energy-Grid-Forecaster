<div align="center">

# ⚡ Netz-AI

### Germany Power Grid Forecaster

*Predicting the Residual Load of the German Energy Grid using a Temporal Fusion Transformer*

[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-ff4b4b?logo=streamlit&logoColor=white)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## 📋 Overview

**Netz-AI** forecasts the next 24 hours of Germany's **Residual Load** (total demand minus renewable generation) using a state-of-the-art **Temporal Fusion Transformer (TFT)** trained on 4 years of real grid data from [SMARD.de](https://smard.de) and weather data from [Open-Meteo](https://open-meteo.com).

The model provides **probabilistic forecasts** (P10 / P50 / P90 quantiles) with built-in **Explainable AI** — showing exactly which variables drove each prediction.

<div align="center">
<img src="assets/forecast_demo.png" alt="Forecast Demo" width="800"/>
</div>

---

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│   Data Sources   │───▶│  Preprocessing   │───▶│  Model Training  │
│  SMARD + Meteo   │    │  Scale + Encode  │    │  TFT (PyTorch)   │
└─────────────────┘    └──────────────────┘    └──────────────────┘
                                                         │
┌─────────────────┐    ┌──────────────────┐              ▼
│   Streamlit UI   │◀──│  Forecast Engine  │◀── Best Checkpoint
│   Dashboard      │    │  forecast_tomorrow│
└─────────────────┘    └──────────────────┘
```

| Component | Description |
|-----------|-------------|
| **Data Harvesting** | 4 years (2022–2026) of hourly data: 14 grid metrics + 3 weather variables |
| **Preprocessing** | Cyclical time features, StandardScaler, time index generation |
| **Model** | Temporal Fusion Transformer — 127.9K parameters, 168h encoder → 24h decoder |
| **Inference** | Quantile loss (P10/P50/P90), uncertainty estimation, variable importance |
| **Dashboard** | Streamlit app with tomorrow's forecast + historical backtesting |

---

## 📁 Project Structure

```
Netz-AI-Project/
├── app.py                          # Streamlit dashboard (entry point)
├── forecast_tomorrow.py            # Backend: data pipeline + forecast logic
├── requirements.txt                # Python dependencies
├── .gitignore
├── LICENSE
├── README.md
│
├── data/                           # Datasets & saved scaler
│   ├── netz_ai_master_4yr.parquet  #   Raw 4-year harvested data
│   ├── netz_ai_ready.parquet       #   Preprocessed model-ready data
│   └── netz_ai_scaler.pkl          #   Fitted StandardScaler
│
├── models/
│   └── lightning_logs/             # TFT checkpoints (per training run)
│
├── notebooks/
│   ├── 01_data_harvesting.ipynb    # SMARD + Open-Meteo data collection
│   ├── 02_preprocessing.ipynb      # Feature engineering & scaling
│   ├── 03_model_training.ipynb     # TFT architecture & training
│   └── 04_evaluation.ipynb         # Predictions, charts, XAI
│
├── assets/                         # Images for README / docs
│   └── forecast_demo.png
│
└── exploration/                    # Early experiments (not production)
```

> **Note:** Data files (`.parquet`), model checkpoints (`.ckpt`), and scalers (`.pkl`) are excluded from git via `.gitignore` due to size. See [Setup](#-setup) to regenerate them.

---

## 🚀 Setup

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/Netz-AI-Project.git
cd Netz-AI-Project
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

### 2. Prepare Data & Model

Run the notebooks in order, or if you already have the data files:

```bash
# Place these files in data/ (or project root):
#   netz_ai_master_4yr.parquet
#   netz_ai_ready.parquet
#   netz_ai_scaler.pkl
#
# Place model checkpoints in models/lightning_logs/ (or lightning_logs/)
```

### 3. Launch Dashboard

```bash
streamlit run app.py
```

### 4. (Optional) Restructure Project

If your files are still in the flat root layout, run:

```bash
python setup_project.py
```

This creates `data/`, `models/`, `notebooks/`, `assets/`, `exploration/` and moves files automatically. The app works with both layouts.

---

## 🔮 Features

### Tomorrow's Forecast
- Auto-detects today's date
- Checks dataset coverage → fetches live SMARD/Open-Meteo data if needed
- New data is **appended to the dataset** so it grows over time
- Shows P10/P50/P90 quantiles with confidence bands

### Historical Backtesting
- Slide to any point in the 4-year dataset
- Compare AI forecast vs actual ground truth
- Accuracy metrics: MAE, RMSE, MAPE, CI coverage

### Explainable AI
- Variable importance from TFT's built-in attention mechanism
- Encoder (past) and decoder (future) feature rankings

---

## 🧮 Model Details

| Parameter | Value |
|-----------|-------|
| Architecture | Temporal Fusion Transformer |
| Parameters | 127.9K |
| Encoder Window | 168 hours (7 days) |
| Prediction Horizon | 24 hours |
| Output | 3 Quantiles (P10, P50, P90) |
| Loss Function | Quantile Loss |
| Training | GPU (CUDA), EarlyStopping, LR scheduler |
| Known Future Reals | time_idx, cyclical time, renewable forecasts |
| Unknown Reals | Consumption, generation, storage, weather, price, target |

---

## 📊 Data Sources

| Source | Data | Resolution |
|--------|------|------------|
| [SMARD.de](https://smard.de) | Grid generation, consumption, storage, forecasts, market price | Quarter-hourly → resampled to hourly |
| [Open-Meteo](https://open-meteo.com) | Temperature, wind speed (100m), solar radiation | Hourly |

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">
<sub>Built with ❤️ using PyTorch, Streamlit, and real German grid data</sub>
</div>
