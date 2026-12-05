"""
Anomaly Detection on Transaction Data
CRISP-DM framework. Compares Isolation Forest vs One-Class SVM vs Local Outlier Factor
on a simulated credit-card-style transaction dataset (amount, hour, merchant_risk, velocity).
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.decomposition import PCA
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

RNG = np.random.default_rng(7)
OUT = "outputs"


def make_dataset(n_normal=4000, n_fraud=80):
    normal = pd.DataFrame({
        "amount": np.abs(RNG.normal(60, 40, n_normal)),
        "hour": RNG.integers(7, 23, n_normal),
        "merchant_risk": np.clip(RNG.normal(0.2, 0.1, n_normal), 0, 1),
        "txn_velocity_1h": RNG.poisson(1.2, n_normal),
    })
    normal["is_fraud"] = 0

    fraud = pd.DataFrame({
        "amount": np.abs(RNG.normal(650, 300, n_fraud)),
        "hour": RNG.integers(0, 6, n_fraud),
        "merchant_risk": np.clip(RNG.normal(0.75, 0.15, n_fraud), 0, 1),
        "txn_velocity_1h": RNG.poisson(6, n_fraud),
    })
    fraud["is_fraud"] = 1

    df = pd.concat([normal, fraud], ignore_index=True).sample(frac=1, random_state=7).reset_index(drop=True)
    return df


def main():
    df = make_dataset()
    df.to_csv("data/transactions.csv", index=False)
    feats = ["amount", "hour", "merchant_risk", "txn_velocity_1h"]
    X = StandardScaler().fit_transform(df[feats])
    contamination = df["is_fraud"].mean()

    models = {
        "IsolationForest": IsolationForest(contamination=contamination, random_state=7, n_estimators=200),
        "OneClassSVM": OneClassSVM(nu=contamination, kernel="rbf", gamma="scale"),
        "LocalOutlierFactor": LocalOutlierFactor(n_neighbors=20, contamination=contamination, novelty=False),
    }

    results = {}
    preds_for_plot = {}
    for name, model in models.items():
        if name == "LocalOutlierFactor":
            raw = model.fit_predict(X)
        else:
            raw = model.fit(X).predict(X)
        pred = (raw == -1).astype(int)  # -1 => anomaly
        preds_for_plot[name] = pred
        results[name] = {
            "precision": round(precision_score(df["is_fraud"], pred), 3),
            "recall": round(recall_score(df["is_fraud"], pred), 3),
            "f1": round(f1_score(df["is_fraud"], pred), 3),
        }

    # Score-based ROC-AUC for Isolation Forest (continuous anomaly score)
    iso = models["IsolationForest"]
    scores = -iso.score_samples(X)  # higher = more anomalous
    results["IsolationForest"]["roc_auc"] = round(roc_auc_score(df["is_fraud"], scores), 3)

    # ---- Plots ----
    pca = PCA(n_components=2, random_state=7)
    coords = pca.fit_transform(X)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (name, pred) in zip(axes, preds_for_plot.items()):
        ax.scatter(coords[:, 0], coords[:, 1], c=pred, cmap="coolwarm", s=8, alpha=0.6)
        ax.set_title(f"{name}\nF1={results[name]['f1']}")
    plt.tight_layout()
    plt.savefig(f"{OUT}/01_model_comparison_pca.png", dpi=130)
    plt.close()

    plt.figure(figsize=(7, 5))
    sns.histplot(scores[df["is_fraud"] == 0], color="steelblue", label="Normal", kde=True, stat="density")
    sns.histplot(scores[df["is_fraud"] == 1], color="crimson", label="Fraud", kde=True, stat="density")
    plt.legend(); plt.title("Isolation Forest anomaly-score distribution")
    plt.xlabel("Anomaly score (higher = more anomalous)")
    plt.tight_layout()
    plt.savefig(f"{OUT}/02_score_distribution.png", dpi=130)
    plt.close()

    summary = {
        "n_transactions": len(df),
        "n_fraud": int(df["is_fraud"].sum()),
        "fraud_rate": round(contamination, 4),
        "model_results": results,
        "best_model_by_f1": max(results, key=lambda k: results[k]["f1"]),
    }
    with open(f"{OUT}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
