"""
segmentation.py
----------------
End-to-end customer segmentation pipeline using K-Means clustering.

Steps:
 1. Load & clean data
 2. Exploratory Data Analysis (EDA) with saved plots
 3. Feature scaling
 4. Determine optimal K (Elbow method + Silhouette score)
 5. Fit final K-Means model
 6. Visualize clusters (2D + 3D)
 7. Profile each segment (business-readable summary)
 8. Persist model + scaler + labeled dataset for deployment

Run:
    python src/segmentation.py
"""

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

sns.set_theme(style="whitegrid")

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "Mall_Customers.csv"
OUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"
OUT_DIR.mkdir(exist_ok=True, parents=True)
MODEL_DIR.mkdir(exist_ok=True, parents=True)

FEATURES = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
# Primary clustering features — matches the classic Mall Customer tutorial,
# which clusters on Income vs Spending Score to get clean, business-readable
# segments (adding raw Age tends to over-fragment the clusters).
CLUSTER_FEATURES = ["Annual Income (k$)", "Spending Score (1-100)"]


# --------------------------------------------------------------------------
# 1. Load & clean
# --------------------------------------------------------------------------
def load_data():
    df = pd.read_csv(DATA_PATH)
    df.drop_duplicates(inplace=True)
    df.dropna(inplace=True)
    print(f"Loaded {len(df)} customer records")
    print(df.describe(include="all").T)
    return df


# --------------------------------------------------------------------------
# 2. EDA
# --------------------------------------------------------------------------
def run_eda(df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, FEATURES):
        sns.histplot(df[col], kde=True, ax=ax, color="#4C72B0")
        ax.set_title(f"Distribution of {col}")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "01_distributions.png", dpi=150)
    plt.close()

    plt.figure(figsize=(5, 4))
    sns.countplot(x="Gender", data=df, palette="Set2")
    plt.title("Gender Split")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "02_gender_split.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 5))
    sns.scatterplot(
        data=df, x="Annual Income (k$)", y="Spending Score (1-100)",
        hue="Gender", palette="Set1", alpha=0.8
    )
    plt.title("Income vs Spending Score")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "03_income_vs_spending.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 5))
    sns.heatmap(df[FEATURES].corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "04_correlation_heatmap.png", dpi=150)
    plt.close()

    print("EDA plots saved to outputs/")


# --------------------------------------------------------------------------
# 3 & 4. Scale + find optimal K
# --------------------------------------------------------------------------
def find_optimal_k(X_scaled, k_range=range(2, 11)):
    inertias, sil_scores = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_scaled, labels))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(list(k_range), inertias, marker="o", color="#4C72B0")
    axes[0].set_xlabel("Number of clusters (K)")
    axes[0].set_ylabel("Inertia (WCSS)")
    axes[0].set_title("Elbow Method")

    axes[1].plot(list(k_range), sil_scores, marker="o", color="#DD8452")
    axes[1].set_xlabel("Number of clusters (K)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_title("Silhouette Analysis")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "05_optimal_k.png", dpi=150)
    plt.close()

    best_k = list(k_range)[int(np.argmax(sil_scores))]
    print(f"Silhouette-recommended K = {best_k} (score={max(sil_scores):.3f})")
    return best_k, inertias, sil_scores


# --------------------------------------------------------------------------
# 5. Fit final model
# --------------------------------------------------------------------------
def fit_kmeans(X_scaled, k):
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    labels = km.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    print(f"Final model: K={k}, silhouette score={score:.3f}")
    return km, labels


# --------------------------------------------------------------------------
# 6. Visualize
# --------------------------------------------------------------------------
def visualize_clusters(df, labels):
    df = df.copy()
    df["Cluster"] = labels

    plt.figure(figsize=(7, 6))
    sns.scatterplot(
        data=df, x="Annual Income (k$)", y="Spending Score (1-100)",
        hue="Cluster", palette="tab10", s=70, alpha=0.85
    )
    plt.title("Customer Segments (Income vs Spending Score)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "06_clusters_2d.png", dpi=150)
    plt.close()

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    scatter = ax.scatter(
        df["Age"], df["Annual Income (k$)"], df["Spending Score (1-100)"],
        c=df["Cluster"], cmap="tab10", s=50, alpha=0.85
    )
    ax.set_xlabel("Age")
    ax.set_ylabel("Annual Income (k$)")
    ax.set_zlabel("Spending Score (1-100)")
    ax.set_title("3D View of Customer Segments")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "07_clusters_3d.png", dpi=150)
    plt.close()

    print("Cluster visualizations saved to outputs/")
    return df


# --------------------------------------------------------------------------
# 7. Profile segments (business-readable labels)
# --------------------------------------------------------------------------
def profile_segments(df):
    profile = df.groupby("Cluster")[FEATURES].mean().round(1)
    profile["Count"] = df.groupby("Cluster").size()
    profile["% of Customers"] = (profile["Count"] / len(df) * 100).round(1)

    def label_row(row):
        income_high = row["Annual Income (k$)"] > df["Annual Income (k$)"].median()
        spend_high = row["Spending Score (1-100)"] > df["Spending Score (1-100)"].median()
        if income_high and spend_high:
            return "Premium / High-Value"
        if income_high and not spend_high:
            return "Frugal High-Earners"
        if not income_high and spend_high:
            return "Impulsive / Budget Spenders"
        return "Low Engagement"

    profile["Segment Label"] = profile.apply(label_row, axis=1)
    profile = profile.sort_values("Cluster")
    profile.to_csv(OUT_DIR / "cluster_profiles.csv")
    print("\nCluster Profiles:\n", profile)
    return profile


# --------------------------------------------------------------------------
# 8. Persist artifacts
# --------------------------------------------------------------------------
def save_artifacts(scaler, model, df_labeled):
    joblib.dump(scaler, MODEL_DIR / "scaler.pkl")
    joblib.dump(model, MODEL_DIR / "kmeans_model.pkl")
    df_labeled.to_csv(OUT_DIR / "customers_with_clusters.csv", index=False)
    print(f"\nSaved model artifacts to {MODEL_DIR}/")
    print(f"Saved labeled dataset to {OUT_DIR}/customers_with_clusters.csv")


# --------------------------------------------------------------------------
def main():
    df = load_data()
    run_eda(df)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[CLUSTER_FEATURES])

    best_k, _, _ = find_optimal_k(X_scaled)
    k_final = best_k

    model, labels = fit_kmeans(X_scaled, k_final)
    df_labeled = visualize_clusters(df, labels)
    profile_segments(df_labeled)
    save_artifacts(scaler, model, df_labeled)

    print("\nPipeline complete. See outputs/ for plots + results, models/ for the trained model.")


if __name__ == "__main__":
    main()
