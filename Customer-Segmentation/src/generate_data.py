"""
generate_data.py
-----------------
Generates a synthetic customer dataset that mirrors the schema and
statistical shape of the popular Kaggle "Mall Customer Segmentation Data"
(CustomerID, Gender, Age, Annual Income (k$), Spending Score (1-100)).

If you have the real Kaggle CSV, just drop it in data/Mall_Customers.csv
with the same column names and skip running this script.
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

N = 200
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "Mall_Customers.csv"


def generate():
    customer_id = np.arange(1, N + 1)
    gender = np.random.choice(["Male", "Female"], size=N, p=[0.44, 0.56])

    # Age: mix of younger and older shoppers
    age = np.clip(np.random.normal(38, 13, N).astype(int), 18, 70)

    # Build 5 latent behavioural groups to make clusters realistic & separable
    group = np.random.choice(range(5), size=N, p=[0.22, 0.20, 0.20, 0.20, 0.18])

    income = np.zeros(N)
    spend = np.zeros(N)

    # group profiles: (income_mean, income_std, spend_mean, spend_std)
    profiles = {
        0: (25, 6, 20, 10),    # low income, low spend
        1: (25, 6, 80, 10),    # low income, high spend (impulsive)
        2: (55, 8, 50, 12),    # mid income, mid spend (average)
        3: (85, 10, 15, 10),   # high income, low spend (careful/frugal)
        4: (85, 10, 85, 10),   # high income, high spend (premium)
    }

    for g, (im, istd, sm, sstd) in profiles.items():
        mask = group == g
        income[mask] = np.random.normal(im, istd, mask.sum())
        spend[mask] = np.random.normal(sm, sstd, mask.sum())

    income = np.clip(income, 15, 140).round(0).astype(int)
    spend = np.clip(spend, 1, 100).round(0).astype(int)

    df = pd.DataFrame({
        "CustomerID": customer_id,
        "Gender": gender,
        "Age": age,
        "Annual Income (k$)": income,
        "Spending Score (1-100)": spend,
    })

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"Saved {len(df)} rows to {OUT_PATH}")
    return df


if __name__ == "__main__":
    generate()
