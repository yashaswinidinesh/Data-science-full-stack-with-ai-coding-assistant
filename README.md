# Data Science Full Stack with AI Coding Assistant

**Course:** CMPE-297, SJSU — Fall 2026
**Author:** Yashaswini Dinesh

This repo replicates the spirit of the reference repo
([dlmastery/data_science_examples](https://github.com/dlmastery/data_science_examples))
by building three complete, independently-runnable data science projects with
my AI coding assistant (Claude), each following the **CRISP-DM** framework end
to end: Business Understanding → Data Understanding → Data Preparation →
Modeling → Evaluation → Deployment artifact.

Rather than cloning the reference repo's large full-stack (React + FastAPI)
apps, I improvised — per the assignment's "use your creativity" note — with
three compact, from-scratch Python projects that I can walk through in full in
the video, with real metrics and real generated plots (no copied code).

See [`PROMPTS.md`](./PROMPTS.md) for every prompt I used with Claude to build this.

Each project also ships as a **tunable Colab notebook** — open it, edit the
parameters cell, and re-run with no local setup:

| Project | Script | Colab |
|---|---|---|
| Customer Segmentation | `01_customer_segmentation/segmentation.py` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yashaswinidinesh/Data-science-full-stack-with-ai-coding-assistant/blob/main/01_customer_segmentation/segmentation_colab.ipynb) |
| Anomaly Detection | `02_anomaly_detection/anomaly.py` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yashaswinidinesh/Data-science-full-stack-with-ai-coding-assistant/blob/main/02_anomaly_detection/anomaly_colab.ipynb) |
| Time Series Forecasting | `03_timeseries_forecasting/forecasting.py` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yashaswinidinesh/Data-science-full-stack-with-ai-coding-assistant/blob/main/03_timeseries_forecasting/forecasting_colab.ipynb) |

Each notebook has a **"🔧 Tunable parameters"** cell near the top (e.g. number
of clusters, fraud rate, forecast horizon, lag features) — change a value and
hit *Runtime → Run all* to see the plots and metrics update.

---

## 📺 Video Walkthrough

**[Watch the demo](https://drive.google.com/drive/folders/1C0nlFAfcKm9_Rer9crjiwwLTiT-7SlDg?usp=share_link)**

The video walks through, for each project: the business problem, the data,
the modeling choices, the evaluation metrics, and a tour of the generated
plots/dashboard outputs.

---

## Project 1 — Customer Segmentation (`01_customer_segmentation/`)

**Business question:** Can we split wholesale customers into actionable
spending segments (small retail vs. restaurant/hotel vs. large chain) using
only their annual category spend?

- **Data:** simulated wholesale-customer annual spend across 6 categories
  (Fresh, Grocery, Milk, Frozen, Detergents/Paper, Delicatessen), built with 3
  realistic underlying business archetypes.
- **Modeling:** log-transform + standardize → K-Means, with k chosen via
  elbow + silhouette score.
- **Run it:** `cd 01_customer_segmentation && python segmentation.py`
- **Key outputs** (`outputs/`):
  - `01_elbow_silhouette.png` — justifies k=3
  - `02_pca_clusters.png` — 2D cluster separation
  - `03_cluster_profile_heatmap.png` — average spend per cluster
  - `summary.json` — cluster sizes + alignment with the known archetypes
- **Result:** clean 3-way separation (silhouette ≈ 0.4+), clusters align
  strongly with the underlying business channel they were generated from.

## Project 2 — Anomaly / Fraud Detection (`02_anomaly_detection/`)

**Business question:** Which unsupervised anomaly detection method best flags
fraudulent transactions in a highly imbalanced (≈2% fraud) dataset?

- **Data:** simulated transactions (amount, hour, merchant risk score,
  1-hour transaction velocity) with realistic fraud vs. normal distributions.
- **Modeling:** Isolation Forest vs. One-Class SVM vs. Local Outlier Factor,
  all tuned to the true contamination rate.
- **Run it:** `cd 02_anomaly_detection && python anomaly.py`
- **Key outputs** (`outputs/`):
  - `01_model_comparison_pca.png` — what each model flagged, in PCA space
  - `02_score_distribution.png` — Isolation Forest anomaly score histogram
  - `summary.json` — precision/recall/F1 (+ROC-AUC) per model
- **Result:** Isolation Forest was the clear winner (F1 = 1.0 on this
  synthetic set), LOF struggled most — a realistic finding, since LOF is
  density-based and less suited to this feature mix.

## Project 3 — Time Series Forecasting (`03_timeseries_forecasting/`)

**Business question:** How well can we forecast daily retail demand 60 days
out, and does a simple ML model beat classical baselines?

- **Data:** simulated 2 years of daily demand with trend, weekly + yearly
  seasonality, noise, and random promo spikes.
- **Modeling:** Naive seasonal baseline vs. Holt-Winters exponential
  smoothing vs. Gradient Boosting with lag/rolling-mean features.
- **Run it:** `cd 03_timeseries_forecasting && python forecasting.py`
- **Key outputs** (`outputs/`):
  - `01_forecast_comparison.png` — all 3 forecasts vs. actuals
  - `02_feature_importance.png` — which lags matter most to the ML model
  - `summary.json` — MAE/MAPE per model
- **Result:** the naive seasonal baseline was surprisingly competitive (MAPE
  ≈ 8.5%), a good teaching moment on why simple baselines matter before
  reaching for ML.

---

## Setup

```bash
pip install -r requirements.txt
cd 0X_<project_name>
python <script>.py
```

Each script is self-contained: it generates its own dataset into `data/`,
writes plots + a `summary.json` into `outputs/`, and prints the summary to
stdout.

## Repo structure

```
.
├── PROMPTS.md                     # every prompt used to build this
├── 01_customer_segmentation/
│   ├── segmentation.py
│   ├── segmentation_colab.ipynb   # tunable Colab version
│   ├── data/
│   └── outputs/
├── 02_anomaly_detection/
│   ├── anomaly.py
│   ├── anomaly_colab.ipynb        # tunable Colab version
│   ├── data/
│   └── outputs/
└── 03_timeseries_forecasting/
    ├── forecasting.py
    ├── forecasting_colab.ipynb    # tunable Colab version
    ├── data/
    └── outputs/
```
