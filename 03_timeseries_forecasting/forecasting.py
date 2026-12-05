"""
Time Series Forecasting: Daily Retail Demand
CRISP-DM framework. Compares a naive seasonal baseline, Holt-Winters exponential
smoothing, and a gradient-boosted regression-with-lag-features model.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

RNG = np.random.default_rng(3)
OUT = "outputs"


def make_series(n_days=730):
    t = np.arange(n_days)
    trend = 200 + 0.15 * t
    weekly = 40 * np.sin(2 * np.pi * t / 7 - 1.2)
    yearly = 60 * np.sin(2 * np.pi * t / 365.25)
    noise = RNG.normal(0, 15, n_days)
    # a couple of promo spikes
    spikes = np.zeros(n_days)
    for d in RNG.choice(n_days, 8, replace=False):
        spikes[d] += RNG.uniform(80, 150)
    y = np.clip(trend + weekly + yearly + noise + spikes, 10, None)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    return pd.DataFrame({"date": dates, "demand": y})


def make_features(df, lags=(1, 2, 3, 7, 14)):
    out = df.copy()
    for lag in lags:
        out[f"lag_{lag}"] = out["demand"].shift(lag)
    out["dow"] = out["date"].dt.dayofweek
    out["doy"] = out["date"].dt.dayofyear
    out["rolling_mean_7"] = out["demand"].shift(1).rolling(7).mean()
    return out.dropna().reset_index(drop=True)


def main():
    df = make_series()
    df.to_csv("data/daily_demand.csv", index=False)

    horizon = 60
    train, test = df.iloc[:-horizon], df.iloc[-horizon:]

    # ---- Baseline: naive seasonal (value from 7 days prior) ----
    naive_pred = df["demand"].shift(7).iloc[-horizon:].values

    # ---- Holt-Winters ----
    hw = ExponentialSmoothing(
        train["demand"], trend="add", seasonal="add", seasonal_periods=7
    ).fit()
    hw_pred = hw.forecast(horizon).values

    # ---- Gradient Boosting with lag features ----
    feat_df = make_features(df)
    feat_cols = [c for c in feat_df.columns if c not in ("date", "demand")]
    train_feat = feat_df.iloc[:-horizon]
    test_feat = feat_df.iloc[-horizon:]
    gbr = GradientBoostingRegressor(random_state=3, n_estimators=300, max_depth=3, learning_rate=0.05)
    gbr.fit(train_feat[feat_cols], train_feat["demand"])
    gbr_pred = gbr.predict(test_feat[feat_cols])

    def metrics(y_true, y_pred):
        return {
            "MAE": round(mean_absolute_error(y_true, y_pred), 2),
            "MAPE": round(mean_absolute_percentage_error(y_true, y_pred) * 100, 2),
        }

    results = {
        "NaiveSeasonal": metrics(test["demand"].values, naive_pred),
        "HoltWinters": metrics(test["demand"].values, hw_pred),
        "GradientBoosting": metrics(test_feat["demand"].values, gbr_pred),
    }

    # ---- Plots ----
    plt.figure(figsize=(13, 5))
    plt.plot(df["date"], df["demand"], label="History", color="gray", alpha=0.5)
    plt.plot(test["date"], test["demand"].values, label="Actual", color="black")
    plt.plot(test["date"], naive_pred, label="Naive Seasonal", linestyle="--")
    plt.plot(test["date"], hw_pred, label="Holt-Winters", linestyle="--")
    plt.plot(test_feat["date"], gbr_pred, label="Gradient Boosting", linestyle="--")
    plt.legend(); plt.title("60-day Demand Forecast: Model Comparison")
    plt.xlabel("Date"); plt.ylabel("Demand")
    plt.tight_layout()
    plt.savefig(f"{OUT}/01_forecast_comparison.png", dpi=130)
    plt.close()

    importances = pd.Series(gbr.feature_importances_, index=feat_cols).sort_values()
    plt.figure(figsize=(7, 5))
    importances.plot(kind="barh", color="seagreen")
    plt.title("Gradient Boosting Feature Importance")
    plt.tight_layout()
    plt.savefig(f"{OUT}/02_feature_importance.png", dpi=130)
    plt.close()

    summary = {
        "series_length_days": len(df),
        "test_horizon_days": horizon,
        "model_results": results,
        "best_model_by_mape": min(results, key=lambda k: results[k]["MAPE"]),
    }
    with open(f"{OUT}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
