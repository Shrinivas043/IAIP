"""
app.py — Streamlit deployment for Customer Segmentation
---------------------------------------------------------
Run locally:
    streamlit run src/app.py

Deploy free on Streamlit Community Cloud:
    1. Push this folder to a GitHub repo
    2. Go to https://share.streamlit.io -> New app
    3. Point it at src/app.py -> Deploy

The app loads the pre-trained KMeans model + scaler (models/) and lets a
user either explore the existing segments or classify a brand-new customer
by entering their Annual Income and Spending Score.
"""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "outputs"

st.set_page_config(page_title="Customer Segmentation", layout="wide", page_icon="🛍️")


@st.cache_resource
def load_artifacts():
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    model = joblib.load(MODEL_DIR / "kmeans_model.pkl")
    return scaler, model


@st.cache_data
def load_data():
    return pd.read_csv(OUT_DIR / "customers_with_clusters.csv")


SEGMENT_NAMES = {
    "Premium / High-Value": "High income, high spending — your best customers. Prioritize loyalty perks & early access.",
    "Frugal High-Earners": "High income, low-to-mid spending — untapped potential. Target with premium/value messaging.",
    "Impulsive / Budget Spenders": "Lower income, high spending — price-sensitive but engaged. Good for promos & bundles.",
    "Low Engagement": "Lower income, low spending — minimal engagement. Low marketing priority.",
}


def main():
    st.title("🛍️ Customer Segmentation Dashboard")
    st.caption("K-Means clustering on customer purchasing behavior")

    scaler, model = load_artifacts()
    df = load_data()

    tab1, tab2, tab3 = st.tabs(["📊 Overview", "🔍 Explore Segments", "🧮 Classify a New Customer"])

    with tab1:
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Customers", len(df))
        col2.metric("Segments Found", df["Cluster"].nunique())
        col3.metric("Avg. Spending Score", f"{df['Spending Score (1-100)'].mean():.1f}")

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.scatterplot(
            data=df, x="Annual Income (k$)", y="Spending Score (1-100)",
            hue="Cluster", palette="tab10", s=80, alpha=0.85, ax=ax
        )
        ax.set_title("Customer Segments")
        st.pyplot(fig)

    with tab2:
        cluster_ids = sorted(df["Cluster"].unique())
        chosen = st.selectbox("Select a segment to inspect", cluster_ids)
        subset = df[df["Cluster"] == chosen]

        c1, c2 = st.columns([1, 2])
        with c1:
            st.metric("Customers in segment", len(subset))
            st.write(subset[["Age", "Annual Income (k$)", "Spending Score (1-100)"]].describe().round(1))
        with c2:
            st.dataframe(subset, use_container_width=True, height=350)

    with tab3:
        st.write("Enter a new customer's profile to predict which segment they belong to:")
        c1, c2 = st.columns(2)
        income = c1.slider("Annual Income (k$)", 10, 150, 60)
        spend = c2.slider("Spending Score (1-100)", 1, 100, 50)

        if st.button("Predict Segment", type="primary"):
            X_new = scaler.transform([[income, spend]])
            cluster = int(model.predict(X_new)[0])
            st.success(f"Predicted Segment: **Cluster {cluster}**")

            fig, ax = plt.subplots(figsize=(7, 5))
            sns.scatterplot(
                data=df, x="Annual Income (k$)", y="Spending Score (1-100)",
                hue="Cluster", palette="tab10", s=60, alpha=0.5, ax=ax, legend=False
            )
            ax.scatter([income], [spend], color="black", s=250, marker="*", label="New customer")
            ax.legend()
            ax.set_title("New Customer vs Existing Segments")
            st.pyplot(fig)


if __name__ == "__main__":
    main()
