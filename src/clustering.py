"""
Superstore - Clustering of orders.

Reproducible Python implementation of the final pipeline developed in
notebooks/05_Clustering.ipynb:

    1. Load the Orders sheet and aggregate the transaction lines to the
       order level (5,111 orders): total sales, total quantity, total profit,
       number of product lines and sales-weighted discount.
    2. Clustering features: Sales, Quantity and Discount, standardized
       (Scenario A, selected in the notebook over the log-transformed variant).
    3. Two algorithms with K = 3:
         - K-Means (k-means++, 20 initializations)
         - Agglomerative hierarchical clustering (Ward linkage)
    4. Evaluation: Silhouette, Davies-Bouldin, Calinski-Harabasz, Dunn index,
       inertia, execution time, and K-Means stability (Adjusted Rand Index
       over five 80% subsamples).
    5. Business profile of each cluster (profitability is used only after
       clustering, never as a clustering feature).

Usage (from the project root):
    python src/clustering.py
    python src/clustering.py --evaluate-k   # also compare K = 2..10 for both algorithms
    python src/clustering.py --export       # write outputs/Final_Order_Clustering.csv
"""

from __future__ import annotations

import argparse
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
N_CLUSTERS = 3
FEATURES = ["Sales", "Quantity", "Discount"]


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------
def load_orders(data_path: Path) -> pd.DataFrame:
    orders = pd.read_excel(data_path, sheet_name="Orders", engine="calamine")
    assert len(orders) == 10194 and orders["Row ID"].is_unique
    for col in ["Region", "Segment", "Ship Mode"]:
        assert (orders.groupby("Order ID")[col].nunique() == 1).all(), f"{col} varies within an order"
    return orders


def aggregate_orders(orders: pd.DataFrame) -> pd.DataFrame:
    """One row per order; the discount is weighted by the sales of each line."""
    order_data = orders.groupby("Order ID").agg(
        Sales=("Sales", "sum"),
        Quantity=("Quantity", "sum"),
        Total_Profit=("Profit", "sum"),
        Number_of_Product_Lines=("Row ID", "count"),
    )
    weighted = (orders["Sales"] * orders["Discount"]).groupby(orders["Order ID"]).sum()
    order_data["Discount"] = weighted / order_data["Sales"]
    for col in ["Region", "Segment", "Ship Mode"]:
        order_data[col] = orders.groupby("Order ID")[col].first()
    order_data["Loss_Making"] = (order_data["Total_Profit"] < 0).astype(int)

    # Reconciliation with the transaction-level data
    assert len(order_data) == 5111
    assert np.isclose(order_data["Sales"].sum(), orders["Sales"].sum())
    assert np.isclose(order_data["Total_Profit"].sum(), orders["Profit"].sum())
    assert order_data["Number_of_Product_Lines"].sum() == len(orders)
    return order_data


def scale_features(order_data: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(StandardScaler().fit_transform(order_data[FEATURES]),
                        columns=FEATURES, index=order_data.index)


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------
def dunn_index(X: np.ndarray, labels: np.ndarray) -> float:
    """Smallest distance between two clusters / largest cluster diameter (higher is better)."""
    clusters = [X[labels == k] for k in np.unique(labels)]
    max_diameter = max(pdist(c).max() if len(c) > 1 else 0.0 for c in clusters)
    min_separation = min(cdist(a, b).min() for a, b in combinations(clusters, 2))
    return min_separation / max_diameter


def evaluate_clustering(X: pd.DataFrame, labels: np.ndarray) -> dict:
    values = X.to_numpy()
    return {
        "Silhouette": silhouette_score(values, labels),
        "Davies_Bouldin": davies_bouldin_score(values, labels),
        "Calinski_Harabasz": calinski_harabasz_score(values, labels),
        "Dunn": dunn_index(values, labels),
    }


def kmeans_stability(X: pd.DataFrame, n_runs: int = 5, fraction: float = 0.8) -> list[float]:
    """Adjusted Rand Index between K-Means runs on different 80% subsamples (common orders)."""
    runs = []
    for run in range(n_runs):
        subset = X.sample(frac=fraction, random_state=100 + run)
        labels = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=20).fit_predict(subset)
        runs.append(pd.Series(labels, index=subset.index))
    scores = []
    for i, j in combinations(range(n_runs), 2):
        common = runs[i].index.intersection(runs[j].index)
        scores.append(adjusted_rand_score(runs[i].loc[common], runs[j].loc[common]))
    return scores


def compare_k(X: pd.DataFrame, k_values=range(2, 11)) -> pd.DataFrame:
    """Internal validation metrics of both algorithms for several numbers of clusters."""
    rows = []
    for k in k_values:
        for name, model in [
            ("K-Means", KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)),
            ("Agglomerative", AgglomerativeClustering(n_clusters=k, linkage="ward")),
        ]:
            labels = model.fit_predict(X)
            rows.append({"Algorithm": name, "K": k,
                         "Silhouette": silhouette_score(X, labels),
                         "Davies_Bouldin": davies_bouldin_score(X, labels),
                         "Calinski_Harabasz": calinski_harabasz_score(X, labels)})
    return pd.DataFrame(rows)


def business_profile(order_data: pd.DataFrame, label_col: str) -> pd.DataFrame:
    profile = order_data.groupby(label_col).agg(
        Orders=("Sales", "size"),
        Average_Sales=("Sales", "mean"),
        Average_Quantity=("Quantity", "mean"),
        Average_Discount=("Discount", "mean"),
        Total_Profit=("Total_Profit", "sum"),
        Loss_Orders=("Loss_Making", "sum"),
    )
    profile["Loss_Rate_%"] = profile["Loss_Orders"] / profile["Orders"] * 100
    profile["Share_of_Orders_%"] = profile["Orders"] / len(order_data) * 100
    profile["Share_of_Loss_Orders_%"] = profile["Loss_Orders"] / order_data["Loss_Making"].sum() * 100
    return profile


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def run(project_root: Path, evaluate_k: bool = False, export: bool = False):
    order_data = aggregate_orders(load_orders(project_root / "data" / "Superstore.xls"))
    X = scale_features(order_data)
    print(f"Orders: {len(order_data):,} | Features: {FEATURES} (standardized)")

    if evaluate_k:
        print("\nINTERNAL VALIDATION FOR K = 2..10")
        print(compare_k(X).round(4).to_string(index=False))

    models = {
        "K-Means": KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=20),
        "Agglomerative (Ward)": AgglomerativeClustering(n_clusters=N_CLUSTERS, linkage="ward"),
    }
    rows, labels_by_model = [], {}
    for name, model in models.items():
        start = time.perf_counter()
        labels = model.fit_predict(X)
        elapsed = time.perf_counter() - start
        labels_by_model[name] = labels
        row = {"Algorithm": name, "K": N_CLUSTERS, **evaluate_clustering(X, labels),
               "Inertia": getattr(model, "inertia_", np.nan), "Fit_time_s": elapsed}
        rows.append(row)
    metrics = pd.DataFrame(rows)

    ari = kmeans_stability(X)
    agreement = adjusted_rand_score(labels_by_model["K-Means"], labels_by_model["Agglomerative (Ward)"])

    results = order_data.copy()
    results["KMeans_Cluster"] = labels_by_model["K-Means"]
    results["Agglomerative_Cluster"] = labels_by_model["Agglomerative (Ward)"]

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    print("\nFINAL CLUSTERING EVALUATION (all orders)")
    print(metrics.round(4).to_string(index=False))
    print(f"\nK-Means stability over 5 subsamples: mean ARI = {np.mean(ari):.4f} "
          f"(min {np.min(ari):.4f}, max {np.max(ari):.4f})")
    print(f"Agreement between K-Means and Agglomerative (ARI): {agreement:.4f}")

    for label_col in ["KMeans_Cluster", "Agglomerative_Cluster"]:
        print(f"\nBUSINESS PROFILE - {label_col}")
        print(business_profile(results, label_col).round(2).to_string())

    if export:
        path = project_root / "outputs" / "Final_Order_Clustering.csv"
        path.parent.mkdir(exist_ok=True)
        results.reset_index().to_csv(path, index=False)
        print(f"\nExported cluster assignments to {path}")

    return metrics, results


def main():
    parser = argparse.ArgumentParser(description="Superstore order clustering")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Project root containing data/Superstore.xls")
    parser.add_argument("--evaluate-k", action="store_true", help="Compare K = 2..10 for both algorithms")
    parser.add_argument("--export", action="store_true", help="Write outputs/Final_Order_Clustering.csv")
    args = parser.parse_args()
    run(args.root, evaluate_k=args.evaluate_k, export=args.export)


if __name__ == "__main__":
    main()
