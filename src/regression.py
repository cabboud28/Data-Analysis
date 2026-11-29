"""
Superstore - Regression of transaction profit.

Reproducible Python implementation of the final pipeline developed in
notebooks/03_Regression.ipynb:

    1. Load the Orders sheet and engineer the date features
       (year, cyclical month and day-of-week encodings).
    2. Chronological split: training 2021-2023, test 2024
       (all lines of an order fall in the same partition).
    3. Three models, all predicting the profit of each transaction line:
         - Mean baseline (DummyRegressor)
         - Linear Regression (scaled numerical features, one-hot categories)
         - Random Forest Regressor, default (300 trees) and tuned
    4. Evaluation on 2024 with MAE, MSE, RMSE and R2.

The tuned Random Forest hyperparameters were selected in the notebook
(Section 12: RandomizedSearchCV, 20 configurations, 5-fold TimeSeriesSplit,
scored by MAE). They are fixed here so that the script runs quickly; use
--tune to repeat the search.

Usage (from the project root):
    python src/regression.py
    python src/regression.py --tune      # repeat the hyperparameter search
    python src/regression.py --export    # also write the 2024 predictions to outputs/
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
CUTOFF = pd.Timestamp("2024-01-01")

NUMERICAL_FEATURES = [
    "Sales", "Quantity", "Discount", "Order_Year",
    "Month_Sin", "Month_Cos", "Weekday_Sin", "Weekday_Cos",
]
CATEGORICAL_FEATURES = ["Category", "Sub-Category", "Region", "Segment", "Ship Mode"]
FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
TARGET = "Profit"

# Selected in notebook 03, Section 12 (RandomizedSearchCV, best cross-validated MAE)
TUNED_RF_PARAMS = {
    "n_estimators": 300,
    "max_depth": 30,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": 0.8,
}

SEARCH_SPACE = {
    "model__n_estimators": [200, 300, 500],
    "model__max_depth": [None, 10, 15, 20, 30],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": [0.6, 0.8, 1.0],
}


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------
def load_and_prepare(data_path: Path) -> pd.DataFrame:
    """Load the Orders sheet and create the date features used by the models."""
    df = pd.read_excel(data_path, sheet_name="Orders", engine="calamine")
    df["Order Date"] = pd.to_datetime(df["Order Date"])

    assert len(df) == 10194 and df["Row ID"].is_unique
    assert df[FEATURES[:3] + CATEGORICAL_FEATURES + [TARGET]].isna().sum().sum() == 0

    month = df["Order Date"].dt.month
    weekday = df["Order Date"].dt.dayofweek
    df["Order_Year"] = df["Order Date"].dt.year
    df["Month_Sin"] = np.sin(2 * np.pi * month / 12)
    df["Month_Cos"] = np.cos(2 * np.pi * month / 12)
    df["Weekday_Sin"] = np.sin(2 * np.pi * weekday / 7)
    df["Weekday_Cos"] = np.cos(2 * np.pi * weekday / 7)
    return df


def chronological_split(df: pd.DataFrame):
    train = df[df["Order Date"] < CUTOFF]
    test = df[df["Order Date"] >= CUTOFF]
    assert not set(train["Order ID"]) & set(test["Order ID"]), "An order crosses the split"
    assert train["Order Date"].is_monotonic_increasing, "TimeSeriesSplit needs chronological order"
    return train, test


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def linear_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("numerical", Pipeline([("imputer", SimpleImputer(strategy="median")),
                                ("scaler", StandardScaler())]), NUMERICAL_FEATURES),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("encoder", OneHotEncoder(handle_unknown="ignore", drop="first"))]),
         CATEGORICAL_FEATURES),
    ])


def tree_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("numerical", Pipeline([("imputer", SimpleImputer(strategy="median"))]), NUMERICAL_FEATURES),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("encoder", OneHotEncoder(handle_unknown="ignore"))]),
         CATEGORICAL_FEATURES),
    ])


def build_models(rf_params: dict) -> dict:
    return {
        "Mean baseline": DummyRegressor(strategy="mean"),
        "Linear Regression": Pipeline([("preprocessor", linear_preprocessor()),
                                       ("model", LinearRegression())]),
        "Random Forest (default)": Pipeline([
            ("preprocessor", tree_preprocessor()),
            ("model", RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)),
        ]),
        "Random Forest (tuned)": Pipeline([
            ("preprocessor", tree_preprocessor()),
            ("model", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, **rf_params)),
        ]),
    }


def tune_random_forest(X_train, y_train) -> dict:
    """Repeat the notebook's randomized search (5-fold chronological cross-validation)."""
    search = RandomizedSearchCV(
        Pipeline([("preprocessor", tree_preprocessor()),
                  ("model", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1))]),
        param_distributions=SEARCH_SPACE,
        n_iter=20,
        scoring="neg_mean_absolute_error",
        cv=TimeSeriesSplit(n_splits=5),
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    print(f"Best cross-validated MAE: {-search.best_score_:.4f}")
    return {k.replace("model__", ""): v for k, v in search.best_params_.items()}


def evaluate(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred), "MSE": mse,
            "RMSE": np.sqrt(mse), "R2": r2_score(y_true, y_pred)}


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def run(project_root: Path, tune: bool = False, export: bool = False) -> pd.DataFrame:
    df = load_and_prepare(project_root / "data" / "Superstore.xls")
    train, test = chronological_split(df)
    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]
    print(f"Training 2021-2023: {len(train):,} lines | Test 2024: {len(test):,} lines")

    rf_params = TUNED_RF_PARAMS
    if tune:
        print("Repeating the Random Forest hyperparameter search...")
        rf_params = tune_random_forest(X_train, y_train)
        print("Best parameters:", rf_params)

    rows, predictions = [], {}
    for name, model in build_models(rf_params).items():
        start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_time = time.perf_counter() - start
        start = time.perf_counter()
        pred = model.predict(X_test)
        predict_time = time.perf_counter() - start
        predictions[name] = pred
        rows.append({"Model": name, **evaluate(y_test, pred),
                     "Fit_time_s": fit_time, "Predict_time_s": predict_time})

    results = pd.DataFrame(rows)

    if export:
        out = test[["Row ID", "Order ID", "Order Date", "Category", "Sub-Category", "Region",
                    "Segment", "Sales", "Quantity", "Discount", "Profit"]].copy()
        out["Order Date"] = out["Order Date"].dt.strftime("%Y-%m-%d")
        for name in ["Linear Regression", "Random Forest (tuned)"]:
            short = "LR" if name.startswith("Linear") else "RF"
            out[f"{short} Predicted Profit"] = predictions[name]
            out[f"{short} Error"] = out["Profit"] - predictions[name]
        path = project_root / "outputs" / "Final_Transaction_Regression.csv"
        path.parent.mkdir(exist_ok=True)
        out.to_csv(path, index=False)
        print(f"Exported 2024 predictions to {path}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Superstore transaction profit regression")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Project root containing data/Superstore.xls")
    parser.add_argument("--tune", action="store_true", help="Repeat the hyperparameter search")
    parser.add_argument("--export", action="store_true", help="Write the 2024 predictions to outputs/")
    args = parser.parse_args()

    results = run(args.root, tune=args.tune, export=args.export)
    pd.set_option("display.width", 200)
    print("\nFINAL EVALUATION ON 2024 TEST DATA")
    print(results.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
