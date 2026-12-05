"""
Customer Segmentation using K-Means Clustering
CRISP-DM: Business Understanding -> Data Understanding -> Data Prep -> Modeling -> Evaluation -> Deployment

Dataset: Wholesale Customers dataset (built into sklearn-adjacent public mirror is not available,
so we synthesize a realistic wholesale-customer spending dataset with the same structure as the
classic UCI "Wholesale customers" dataset: annual spend across product categories).
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

RNG = np.random.default_rng(42)
OUT = "outputs"

# ---------------------------------------------------------------------------
# 1. Data Understanding / Generation
#    Simulates 3 realistic wholesale-customer archetypes (retail channel vs
#    horeca channel, light vs heavy spenders) across 6 product categories.
# ---------------------------------------------------------------------------
def make_dataset(n=440):
    segments = {
        "Small Retail":   dict(n=180, fresh=(8000, 3000),  grocery=(5000, 2000), milk=(3000, 1200), frozen=(1500, 800),  detergents=(1200, 600), delicatessen=(900, 400)),
        "Horeca (Hotel/Restaurant/Cafe)": dict(n=160, fresh=(15000, 6000), grocery=(2500, 1000), milk=(1500, 700),  frozen=(4000, 1800), detergents=(400, 200),  delicatessen=(1800, 900)),
        "Large Grocery Chain": dict(n=100, fresh=(20000, 8000), grocery=(18000, 7000), milk=(9000, 3500), frozen=(6000, 2500), detergents=(7000, 3000), delicatessen=(2500, 1000)),
    }
    rows = []
    for label, p in segments.items():
        k = p["n"]
        for cat in ["fresh", "grocery", "milk", "frozen", "detergents", "delicatessen"]:
            pass
        for _ in range(k):
            row = {
                "Fresh": max(50, RNG.normal(*p["fresh"])),
                "Grocery": max(50, RNG.normal(*p["grocery"])),
                "Milk": max(50, RNG.normal(*p["milk"])),
                "Frozen": max(50, RNG.normal(*p["frozen"])),
                "Detergents_Paper": max(50, RNG.normal(*p["detergents"])),
                "Delicassen": max(50, RNG.normal(*p["delicatessen"])),
                "true_segment": label,
            }
            rows.append(row)
    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    return df


def main():
    df = make_dataset()
    df.to_csv(f"data/wholesale_customers.csv", index=False)
    feature_cols = ["Fresh", "Grocery", "Milk", "Frozen", "Detergents_Paper", "Delicassen"]

    # ------------------------------------------------------------------
    # 2. Data Preparation: log-transform (spend is right-skewed) + scale
    # ------------------------------------------------------------------
    X_log = np.log1p(df[feature_cols])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_log)

    # ------------------------------------------------------------------
    # 3. Modeling: choose k via elbow + silhouette, then fit KMeans
    # ------------------------------------------------------------------
    inertias, sil_scores = [], []
    k_range = range(2, 8)
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_scaled, km.labels_))

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(list(k_range), inertias, marker="o")
    plt.title("Elbow Method")
    plt.xlabel("k"); plt.ylabel("Inertia")
    plt.subplot(1, 2, 2)
    plt.plot(list(k_range), sil_scores, marker="o", color="darkorange")
    plt.title("Silhouette Score")
    plt.xlabel("k"); plt.ylabel("Score")
    plt.tight_layout()
    plt.savefig(f"{OUT}/01_elbow_silhouette.png", dpi=130)
    plt.close()

    best_k = 3  # matches the business reality of 3 channel archetypes
    km = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(X_scaled)
    df["cluster"] = km.labels_

    # ------------------------------------------------------------------
    # 4. Evaluation: PCA projection + cluster profile
    # ------------------------------------------------------------------
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    plt.figure(figsize=(7, 6))
    sns.scatterplot(x=coords[:, 0], y=coords[:, 1], hue=df["cluster"], palette="viridis", s=40)
    plt.title(f"Customer Segments in PCA space (k={best_k})")
    plt.xlabel("PC1"); plt.ylabel("PC2")
    plt.tight_layout()
    plt.savefig(f"{OUT}/02_pca_clusters.png", dpi=130)
    plt.close()

    profile = df.groupby("cluster")[feature_cols].mean().round(0)
    plt.figure(figsize=(9, 5))
    sns.heatmap(profile, annot=True, fmt=".0f", cmap="YlGnBu")
    plt.title("Average Annual Spend by Cluster ($)")
    plt.tight_layout()
    plt.savefig(f"{OUT}/03_cluster_profile_heatmap.png", dpi=130)
    plt.close()

    cross = pd.crosstab(df["true_segment"], df["cluster"])

    # ------------------------------------------------------------------
    # 5. Deployment artifact: metrics + summary json for README / dashboard
    # ------------------------------------------------------------------
    summary = {
        "n_customers": len(df),
        "chosen_k": best_k,
        "silhouette_at_chosen_k": float(silhouette_score(X_scaled, km.labels_)),
        "cluster_sizes": df["cluster"].value_counts().sort_index().to_dict(),
        "cluster_profile_avg_spend": profile.to_dict(orient="index"),
        "alignment_with_known_channels": cross.to_dict(),
    }
    with open(f"{OUT}/summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
