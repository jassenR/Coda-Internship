"""House Price Prediction - cleaning, EDA, training, evaluation, saving.

Usage:
    python train.py --data data/housing.csv --target price
"""
import argparse, json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REPORTS = Path("reports"); MODELS = Path("models")
REPORTS.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)


def clean(df: pd.DataFrame, target: str) -> pd.DataFrame:
    df = df.drop_duplicates().copy()
    df = df.dropna(subset=[target])              # cannot learn from rows without a price
    df = df[df[target] > 0]
    # Remove extreme target outliers (IQR rule, 3x for a lenient cut)
    q1, q3 = df[target].quantile([0.25, 0.75])
    iqr = q3 - q1
    df = df[df[target].between(q1 - 3 * iqr, q3 + 3 * iqr)]
    return df.reset_index(drop=True)


def explore(df: pd.DataFrame, target: str) -> None:
    print("\n=== SHAPE ===", df.shape)
    print("\n=== DTYPES ===\n", df.dtypes)
    print("\n=== MISSING VALUES ===\n", df.isna().sum()[df.isna().sum() > 0])
    print("\n=== DESCRIBE ===\n", df.describe().T)

    plt.figure(figsize=(7, 4)); sns.histplot(df[target], kde=True)
    plt.title("Target distribution"); plt.tight_layout()
    plt.savefig(REPORTS / "target_distribution.png"); plt.close()

    num = df.select_dtypes("number")
    plt.figure(figsize=(8, 6)); sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Correlation heatmap"); plt.tight_layout()
    plt.savefig(REPORTS / "correlation_heatmap.png"); plt.close()

    corr = num.corr()[target].drop(target).sort_values(key=abs, ascending=False)
    print("\n=== CORRELATION WITH TARGET ===\n", corr)


def build_pipeline(num_cols, cat_cols) -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])
    return Pipeline([("pre", pre), ("model", LinearRegression())])


def main(path: str, target: str) -> None:
    df = clean(pd.read_csv(path), target)
    explore(df, target)

    X, y = df.drop(columns=[target]), df[target]
    num_cols = X.select_dtypes("number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    pipe = build_pipeline(num_cols, cat_cols).fit(X_tr, y_tr)

    pred = pipe.predict(X_te)
    metrics = {
        "MAE": float(mean_absolute_error(y_te, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_te, pred))),
        "R2": float(r2_score(y_te, pred)),
    }
    print("\n=== TEST METRICS ===", json.dumps(metrics, indent=2))

    # Feature importance = |standardized coefficient| (numeric features are scaled)
    names = pipe.named_steps["pre"].get_feature_names_out()
    coefs = pd.Series(pipe.named_steps["model"].coef_, index=names)
    imp = coefs.reindex(coefs.abs().sort_values(ascending=False).index)
    print("\n=== TOP FEATURES (by |coef|) ===\n", imp.head(10))
    plt.figure(figsize=(7, 5)); imp.head(10)[::-1].plot(kind="barh")
    plt.title("Top coefficients"); plt.tight_layout()
    plt.savefig(REPORTS / "feature_importance.png"); plt.close()

    plt.figure(figsize=(5, 5)); plt.scatter(y_te, pred, alpha=0.5)
    lim = [min(y_te.min(), pred.min()), max(y_te.max(), pred.max())]
    plt.plot(lim, lim, "r--"); plt.xlabel("Actual"); plt.ylabel("Predicted")
    plt.tight_layout(); plt.savefig(REPORTS / "actual_vs_predicted.png"); plt.close()

    # Metadata so the Streamlit app can build its form automatically
    meta = {
        "target": target, "metrics": metrics,
        "numeric": {c: {"min": float(X[c].min()), "max": float(X[c].max()),
                        "median": float(X[c].median())} for c in num_cols},
        "categorical": {c: sorted(X[c].dropna().astype(str).unique().tolist()) for c in cat_cols},
    }
    joblib.dump({"pipeline": pipe, "meta": meta}, MODELS / "house_price_model.joblib")
    print("\nSaved models/house_price_model.joblib")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/housing.csv")
    ap.add_argument("--target", default="price")
    a = ap.parse_args()
    main(a.data, a.target)
