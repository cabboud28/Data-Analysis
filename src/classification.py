"""
Superstore - Classification of loss-making transactions (Person 1).

Reproducible Python implementation of the final pipeline developed in
notebooks/04_Classification.ipynb:

    1. Load and validate the Orders sheet.
    2. Engineer the features (cyclical date features, unit price, log sales,
       discount amount) and define the target Loss_Making = Profit < 0.
    3. Chronological split: development 2021-2023, test 2024.
    4. Expanding-window cross-validation (4 half-year validation periods).
    5. Three models:
         - Discount rule baseline (Discount > t, t learned on training data)
         - Logistic Regression (Base features, tuned hyperparameters)
         - Random Forest (Extended features, tuned hyperparameters)
    6. Platt calibration and F1-optimal threshold, both fitted on the
       out-of-fold predictions of 2022-2023 only.
    7. Final evaluation on 2024 and (optionally) export of the predictions
       and of the fitted models.

The hyperparameters were selected in the notebook (Section 9: GridSearchCV
for Logistic Regression, RandomizedSearchCV for Random Forest, both scored by
Average Precision on the same chronological folds). They are fixed here so
that the script runs in a few seconds.

Usage (from the project root):
    python src/classification.py
    python src/classification.py --export          # also writes outputs/
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
CUTOFF = pd.Timestamp("2024-01-01")
VALIDATION_PERIODS = [
    ("2022-01-01", "2022-07-01"),
    ("2022-07-01", "2023-01-01"),
    ("2023-01-01", "2023-07-01"),
    ("2023-07-01", "2024-01-01"),
]

# ---------------------------------------------------------------------------
# Feature sets (Section 4 of the notebook)
# ---------------------------------------------------------------------------
TEMPORAL = ["Month_Sin", "Month_Cos", "Weekday_Sin", "Weekday_Cos"]
BASE_NUM = ["Sales", "Quantity", "Discount"] + TEMPORAL
BASE_CAT = ["Category", "Sub-Category", "Region", "Segment", "Ship Mode"]
EXT_NUM = BASE_NUM + ["Unit_Price", "Log_Sales", "Discount_Amount"]
EXT_CAT = BASE_CAT + ["State/Province"]

FEATURE_SETS = {
    "Base": (BASE_NUM, BASE_CAT),
    "Extended": (EXT_NUM, EXT_CAT),
}

# Final configurations selected in the notebook (Sections 8-9)
FINAL_CONFIG = {
    "Logistic Regression": {
        "feature_set": "Base",
        "scale": True,
        "estimator": LogisticRegression(
            C=10, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE
        ),
    },
    "Random Forest": {
        "feature_set": "Extended",
        "scale": False,
        "estimator": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=2,
            min_samples_leaf=2,
            max_features=0.5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    },
}

THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------
def load_orders(data_path: Path) -> pd.DataFrame:
    """Load the Orders sheet and run the essential validation checks."""
    orders = pd.read_excel(data_path, sheet_name="Orders", engine="calamine")
    orders["Order Date"] = pd.to_datetime(orders["Order Date"])

    assert len(orders) == 10194, "Unexpected number of rows"
    assert orders["Row ID"].is_unique, "Row ID must be unique"
    assert orders.isna().sum().sum() == 0, "Unexpected missing values"
    assert (orders.groupby("Order ID")["Order Date"].nunique() == 1).all(), \
        "Each order must have a single order date"
    return orders


def engineer_features(orders: pd.DataFrame) -> pd.DataFrame:
    """Create the target and all engineered features (known at the time of sale)."""
    df = orders.copy()
    df["Loss_Making"] = (df["Profit"] < 0).astype(int)

    month = df["Order Date"].dt.month
    weekday = df["Order Date"].dt.dayofweek
    df["Month_Sin"] = np.sin(2 * np.pi * month / 12)
    df["Month_Cos"] = np.cos(2 * np.pi * month / 12)
    df["Weekday_Sin"] = np.sin(2 * np.pi * weekday / 7)
    df["Weekday_Cos"] = np.cos(2 * np.pi * weekday / 7)

    # Sales is recorded after discount: list value = Sales / (1 - Discount)
    df["Unit_Price"] = df["Sales"] / df["Quantity"]
    df["Log_Sales"] = np.log1p(df["Sales"])
    df["Discount_Amount"] = df["Sales"] / (1 - df["Discount"]) - df["Sales"]

    return df.sort_values(["Order Date", "Row ID"]).reset_index(drop=True)


def chronological_split(df: pd.DataFrame):
    """Development = 2021-2023, test = 2024. Whole orders stay on one side."""
    dev = df[df["Order Date"] < CUTOFF].reset_index(drop=True)
    test = df[df["Order Date"] >= CUTOFF].reset_index(drop=True)
    assert not set(dev["Order ID"]) & set(test["Order ID"])
    return dev, test


def expanding_window_folds(dev: pd.DataFrame):
    """Train on everything before a date, validate on the following six months."""
    folds = []
    for start, end in VALIDATION_PERIODS:
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        train_pos = np.where(dev["Order Date"] < start)[0]
        val_pos = np.where((dev["Order Date"] >= start) & (dev["Order Date"] < end))[0]
        folds.append((train_pos, val_pos))
    return folds


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def make_preprocessor(num_features, cat_features, scale_numeric):
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_features),
        ("cat", cat_pipeline, cat_features),
    ])


def make_pipeline(name: str) -> Pipeline:
    cfg = FINAL_CONFIG[name]
    num, cat = FEATURE_SETS[cfg["feature_set"]]
    return Pipeline([
        ("preprocessor", make_preprocessor(num, cat, cfg["scale"])),
        ("model", clone(cfg["estimator"])),
    ])


def model_columns(name: str):
    num, cat = FEATURE_SETS[FINAL_CONFIG[name]["feature_set"]]
    return num + cat


class DiscountRuleClassifier(BaseEstimator, ClassifierMixin):
    """Baseline: predict a loss when Discount > threshold (threshold maximizes training F1)."""

    def __init__(self, column="Discount"):
        self.column = column

    def fit(self, X, y):
        d, y = X[self.column].to_numpy(), np.asarray(y)
        scores = {t: f1_score(y, (d > t).astype(int), zero_division=0) for t in np.unique(d)}
        self.threshold_ = max(scores, key=scores.get)
        self.rate_by_level_ = pd.Series(y).groupby(d).mean()
        self.global_rate_ = y.mean()
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        return (X[self.column].to_numpy() > self.threshold_).astype(int)

    def predict_proba(self, X):
        p = X[self.column].map(self.rate_by_level_).fillna(self.global_rate_).to_numpy()
        return np.column_stack([1 - p, p])


class PlattCalibrator:
    """Monotonic recalibration of probabilities (logistic regression on the log-odds)."""

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, p, y):
        self.model_ = LogisticRegression(C=1e6, max_iter=1000).fit(self._logit(p), y)
        return self

    def transform(self, p):
        return self.model_.predict_proba(self._logit(p))[:, 1]


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def compute_metrics(y_true, y_pred, y_prob) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Avg_Precision": average_precision_score(y_true, y_prob),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "Balanced_Acc": balanced_accuracy_score(y_true, y_pred),
        "ROC_AUC": roc_auc_score(y_true, y_prob),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Brier": brier_score_loss(y_true, y_prob),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }


def out_of_fold_probabilities(name, dev, y_dev, folds):
    """Probabilities for 2022-2023, each produced by a model trained only on earlier data."""
    X = dev[model_columns(name)]
    oof = np.full(len(dev), np.nan)
    for train_pos, val_pos in folds:
        model = make_pipeline(name).fit(X.iloc[train_pos], y_dev.iloc[train_pos])
        oof[val_pos] = model.predict_proba(X.iloc[val_pos])[:, 1]
    return oof


def best_threshold(y_true, probs) -> float:
    f1s = [f1_score(y_true, (probs >= t).astype(int), zero_division=0) for t in THRESHOLD_GRID]
    return float(THRESHOLD_GRID[int(np.argmax(f1s))])


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def run(project_root: Path, export: bool = False) -> pd.DataFrame:
    data_path = project_root / "data" / "Superstore.xls"
    df = engineer_features(load_orders(data_path))
    dev, test = chronological_split(df)
    y_dev, y_test = dev["Loss_Making"], test["Loss_Making"]
    folds = expanding_window_folds(dev)
    oof_mask = np.zeros(len(dev), dtype=bool)
    for _, val_pos in folds:
        oof_mask[val_pos] = True

    print(f"Development 2021-2023: {len(dev):,} lines | Test 2024: {len(test):,} lines "
          f"({int(y_test.sum())} losses)")

    rows, test_probs, test_preds, final = [], {}, {}, {}

    # Baseline: discount rule
    rule = DiscountRuleClassifier().fit(dev, y_dev)
    test_probs["Discount rule"] = rule.predict_proba(test)[:, 1]
    test_preds["Discount rule"] = rule.predict(test)
    rows.append({"Model": f"Discount rule (Discount > {rule.threshold_:.2f})",
                 **compute_metrics(y_test, test_preds["Discount rule"], test_probs["Discount rule"])})

    # Machine learning models
    for name in FINAL_CONFIG:
        # 1. Calibration + threshold from out-of-fold predictions (2022-2023 only)
        oof = out_of_fold_probabilities(name, dev, y_dev, folds)[oof_mask]
        y_oof = y_dev.to_numpy()[oof_mask]
        calibrator = PlattCalibrator().fit(oof, y_oof)
        threshold = best_threshold(y_oof, calibrator.transform(oof))

        # 2. Final model on the whole development period
        model = make_pipeline(name)
        start = time.perf_counter()
        model.fit(dev[model_columns(name)], y_dev)
        fit_time = time.perf_counter() - start

        # 3. Single evaluation on 2024
        prob = calibrator.transform(model.predict_proba(test[model_columns(name)])[:, 1])
        pred = (prob >= threshold).astype(int)
        test_probs[name], test_preds[name] = prob, pred
        final[name] = {"pipeline": model, "calibrator": calibrator.model_, "threshold": threshold,
                       "features": model_columns(name)}
        rows.append({"Model": f"{name} (calibrated, threshold {threshold:.2f})",
                     **compute_metrics(y_test, pred, prob), "Fit_time_s": fit_time})

    results = pd.DataFrame(rows)

    if export:
        out_dir = project_root / "outputs"
        (out_dir / "models").mkdir(parents=True, exist_ok=True)
        preds = test[["Row ID", "Order ID", "Category", "Sub-Category", "Region", "State/Province",
                      "Discount", "Sales", "Profit", "Loss_Making"]].copy()
        preds["Rule_Pred"] = test_preds["Discount rule"]
        for short, name in [("LR", "Logistic Regression"), ("RF", "Random Forest")]:
            preds[f"{short}_Prob"] = test_probs[name]
            preds[f"{short}_Pred"] = test_preds[name]
        preds.to_csv(out_dir / "classification_script_test_predictions.csv", index=False)
        results.to_csv(out_dir / "classification_script_metrics.csv", index=False)
        joblib.dump(final, out_dir / "models" / "classification_script_models.joblib", compress=3)
        print(f"Exported predictions, metrics and models to {out_dir}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Superstore loss-making transaction classification")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Project root containing data/Superstore.xls")
    parser.add_argument("--export", action="store_true",
                        help="Write test predictions, metrics and fitted models to outputs/")
    args = parser.parse_args()

    results = run(args.root, export=args.export)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    print("\nFINAL EVALUATION ON 2024 TEST DATA")
    print(results.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
