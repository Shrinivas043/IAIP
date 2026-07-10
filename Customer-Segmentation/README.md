# Customer Segmentation using K-Means Clustering

Segments customers by purchasing behavior (income & spending patterns) using
unsupervised K-Means clustering, so a business can target each group with
tailored marketing.

## 📁 Project Structure

```
customer_segmentation/
├── data/
│   └── Mall_Customers.csv          # dataset (CustomerID, Gender, Age, Income, Spending Score)
├── notebooks/
│   └── Customer_Segmentation.ipynb # self-contained notebook — just "Run All", no setup needed
├── src/
│   ├── generate_data.py            # builds the synthetic dataset (skip if using real Kaggle CSV)
│   ├── segmentation.py             # full ML pipeline: EDA -> clustering -> profiling -> save model
│   └── app.py                      # Streamlit web app for interactive deployment
├── models/
│   ├── kmeans_model.pkl            # trained K-Means model
│   └── scaler.pkl                  # fitted StandardScaler
├── outputs/
│   ├── 01_distributions.png
│   ├── 02_gender_split.png
│   ├── 03_income_vs_spending.png
│   ├── 04_correlation_heatmap.png
│   ├── 05_optimal_k.png            # elbow method + silhouette score
│   ├── 06_clusters_2d.png
│   ├── 07_clusters_3d.png
│   ├── cluster_profiles.csv        # business summary per segment
│   └── customers_with_clusters.csv # full dataset with cluster labels
├── requirements.txt
└── README.md
```

## 🎯 Objective

Segment customers based on purchasing behavior (Annual Income & Spending
Score) using K-Means clustering, so each segment can be targeted with a
different marketing strategy.

## 📊 Dataset

Uses the schema of the well-known **Kaggle "Mall Customer Segmentation
Data"** dataset: `CustomerID, Gender, Age, Annual Income (k$), Spending Score (1-100)`.

To use the **real** Kaggle dataset instead of the included synthetic one:
1. Download it from Kaggle: search "Mall Customer Segmentation Data" (or
   `vjchoudhary7/customer-segmentation-tutorial-in-python`).
2. Replace `data/Mall_Customers.csv` with the downloaded file (same column names).
3. Re-run `python src/segmentation.py`.

## 🚀 Quickstart

### Option A — Jupyter Notebook (easiest, no setup)

Open `notebooks/Customer_Segmentation.ipynb` in Jupyter, JupyterLab, VS Code,
or Google Colab and select **Run All**. It installs any missing packages
itself, generates the dataset if you haven't supplied the real Kaggle CSV,
runs the full pipeline, and ends with an interactive slider to classify a
new customer. Nothing else to configure.

### Option B — Command line / scripts

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) regenerate the synthetic dataset
python src/generate_data.py

# 3. Run the full ML pipeline (EDA, clustering, plots, saved model)
python src/segmentation.py

# 4. Launch the interactive dashboard
streamlit run src/app.py
```

The dashboard opens at `http://localhost:8501` with three tabs:
- **Overview** — headline metrics + segment scatter plot
- **Explore Segments** — drill into each cluster's stats and members
- **Classify a New Customer** — enter Income/Spending Score, get a live
  cluster prediction plotted against existing customers

## 🧠 Methodology

1. **EDA** — distributions, gender split, income-vs-spending scatter, correlation heatmap
2. **Scaling** — `StandardScaler` on Annual Income & Spending Score
3. **Optimal K** — Elbow method (inertia/WCSS) + Silhouette score across K=2–10
4. **Clustering** — `KMeans(init="k-means++", n_init=10)` fit on scaled features
5. **Profiling** — each cluster is auto-labeled by income/spending relative to the median:
   - **Premium / High-Value** — high income, high spending
   - **Frugal High-Earners** — high income, low/mid spending
   - **Impulsive / Budget Spenders** — low income, high spending
   - **Low Engagement** — low income, low spending
6. **Persistence** — model + scaler saved with `joblib` for reuse in the app

## 🌐 Deploying the App

**Streamlit Community Cloud (free, easiest):**
1. Push this folder to a public GitHub repo
2. Go to https://share.streamlit.io → "New app"
3. Repo → branch → main file path: `src/app.py` → Deploy

**Docker:**
```bash
docker build -t customer-segmentation .
docker run -p 8501:8501 customer-segmentation
```

**Any other host (Render, Railway, EC2, etc.):**
```bash
streamlit run src/app.py --server.port $PORT --server.address 0.0.0.0
```

## 🔧 Tools

Python · Pandas · Scikit-Learn · Matplotlib · Seaborn · Streamlit
