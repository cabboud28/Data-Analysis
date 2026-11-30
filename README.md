# Superstore Profitability Analysis

Final project for **Data Analysis and Visualization (PROG503-EC10)**, Université Antonine.

The project investigates **what makes a retail transaction profitable or loss-making** in the Superstore dataset, using exploratory statistics and three families of machine learning techniques:

| Task | Question | Algorithms |
|---|---|---|
| **Classification** | Can we predict, at the time of sale, whether a transaction will generate a loss? | Logistic Regression, Random Forest (+ discount-rule baseline) |
| **Clustering** | Which order profiles exist, and which of them concentrate the losses? | K-Means, Agglomerative (hierarchical) clustering |
| **Regression** | How much profit will a transaction generate? | Linear Regression, Random Forest Regressor |

The results are visualized in **Tableau** dashboards.

## Dataset

`data/Superstore.xls` (Tableau sample dataset), three sheets:

- **Orders**: 10,194 transaction lines, 5,111 orders, 804 customers, 1,862 products, January 2021 to December 2024 (United States and Canada);
- **Returns**: 296 returned orders (800 rows including duplicates);
- **People**: regional managers.

Target used throughout the project: a transaction line is **loss-making** when `Profit < 0` (1,901 lines, 18.65%).

## Repository structure

```
Data-Analysis/
├── data/
│   └── Superstore.xls
├── notebooks/
│   ├── 01_Data_Inspection.ipynb        data quality, exploratory analysis, statistical tests
│   ├── 02_Exploratory_Analysis.ipynb   explanatory OLS regression and diagnostics
│   ├── 03_Regression.ipynb             profit prediction (Linear Regression, Random Forest)
│   ├── 04_Classification.ipynb         loss prediction (Logistic Regression, Random Forest)
│   └── 05_Clustering.ipynb             segmentation: preliminary (lines) + final (orders), K-Means vs Agglomerative
├── src/                                standalone, reproducible pipelines (no Jupyter needed)
│   ├── classification.py
│   ├── clustering.py
│   └── regression.py
├── outputs/
│   ├── Final_Transaction_Classification.csv   Tableau file: one row per transaction line,
│   │                                          predictions of all models + order cluster
│   ├── Final_Order_Clustering.csv             one row per order with its clusters
│   └── models/classification_models.joblib    fitted classification models
├── requirements.txt
├── .gitignore
└── README.md
```

## How to run

Python 3.11 or later is recommended.

```bash
pip install -r requirements.txt
```

Then open the notebooks in the `notebooks/` folder and run them from top to bottom (each notebook is independent and locates the dataset automatically). The recommended order is 01 → 05.

Each machine learning task can also be run without Jupyter. The scripts reproduce the final results of the notebooks exactly:

```bash
python src/classification.py               # final 2024 metrics of the discount rule, Logistic Regression and Random Forest
python src/regression.py                   # final 2024 metrics of the baseline, Linear Regression and Random Forest
python src/regression.py --tune            # repeat the Random Forest hyperparameter search
python src/clustering.py                   # K-Means and Agglomerative evaluation, stability and cluster profiles
python src/clustering.py --evaluate-k      # compare K = 2..10 for both algorithms
```

Add `--export` to any script to write its results to `outputs/`.

## Methodology highlights

- **Chronological evaluation:** models are developed on 2021–2023 and evaluated once on 2024, the same split for regression and classification. Lines of the same order are never split between training and testing.
- **Time-aware cross-validation:** classification uses four expanding-window folds aligned on dates inside 2021–2023 (model selection, tuning, calibration and threshold choice); regression uses a five-fold `TimeSeriesSplit` (a check in notebook 03 shows that the few orders split at fold boundaries, 0.3% of validation lines, do not change the results).
- **Leakage prevention:** `Profit`, ship dates, returns and customer identifiers are never used as predictors.
- **Baselines:** every supervised model is compared with a naive baseline (mean profit for regression; majority class and a discount business rule for classification).
- **Clustering evaluation:** silhouette, Davies-Bouldin, Calinski-Harabasz and Dunn indices, inertia, execution time, and stability measured with the Adjusted Rand Index; profitability is used only to describe the clusters, never to build them.

## Main results

| Task | Best model | Key result on unseen 2024 data |
|---|---|---|
| Classification | Random Forest (tuned, calibrated) | F1 = 0.874, recall = 90.8%, precision = 84.2%, ROC-AUC = 0.990; flags 97.9% of the 2024 loss amount |
| Regression | Random Forest Regressor (tuned) | MAE = $18.6, RMSE = $104.3, R² = 0.81 |
| Clustering | K-Means, K = 3 (order level) | Silhouette = 0.50, stability ARI = 0.98; a "heavy-discount" cluster (10% of orders) has a 98% loss rate |

**Key business finding:** losses are driven by discounts above 20%, and discounts are set by a **state-level policy** (state × sub-category explains 99.6% of the discount). A limited number of states discount almost every sale, and they concentrate most of the losses.

## Ethics and privacy

- No customer name or identifier is used as a predictor or exported to the Tableau files.
- Models are intended to support a **human review** of proposed discounts, not to refuse sales automatically.
- Limitations (historical sample data, no product cost information, associations rather than causal effects) are documented in each notebook.

