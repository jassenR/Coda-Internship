
import argparse, json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REPORTS = Path("reports"); MODELS = Path("models")
REPORTS.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)

INT32_MAX = 2_147_483_647
BOROUGH_MAP = {
    "New York": "Manhattan", "New York County": "Manhattan", "Manhattan": "Manhattan",
    "Kings County": "Brooklyn", "Brooklyn": "Brooklyn",
    "Queens County": "Queens", "Queens": "Queens",
    "Richmond County": "Staten Island", "Staten Island": "Staten Island",
    "Bronx County": "Bronx", "The Bronx": "Bronx",
}
TYPE_MAP = {
    "Co-op for sale": "Co-op", "Condo for sale": "Condo", "Condop for sale": "Condo",
    "House for sale": "House", "Mobile house for sale": "House",
    "Multi-family home for sale": "Multi-family", "Townhouse for sale": "Townhouse",
    "Land for sale": "Land",
}
FEATURES = ["TYPE_GROUP", "BOROUGH", "BEDS", "BATH", "PROPERTYSQFT"]


def load_data(path: str) -> pd.DataFrame:
    if path.lower().endswith(".zip"):
        import zipfile
        with zipfile.ZipFile(path) as z:
            csvs = [n for n in z.namelist() if n.lower().endswith(".csv")]
            if not csvs:
                raise ValueError(f"No CSV found inside {path}: {z.namelist()}")
            with z.open(csvs[0]) as f:
                return pd.read_csv(f)
    return pd.read_csv(path)


def clean(df: pd.DataFrame, target: str) -> pd.DataFrame:
    log = {"start": len(df)}
    df = df.drop_duplicates().copy(); log["after_dedup"] = len(df)

    df = df[df[target] != INT32_MAX]; log["after_price_sentinel"] = len(df)
    df = df[(df["BEDS"] <= 15) & (df["BATH"] <= 15)]; log["after_beds_baths_cap"] = len(df)

    # Repeated filler value and 16-bit max (65535) are not real sizes; imputed later in the pipeline
    filler = df["PROPERTYSQFT"].mode().iloc[0]
    bad = (df["PROPERTYSQFT"] == filler) | (df["PROPERTYSQFT"] >= 65535)
    log["sqft_set_to_missing"] = int(bad.sum())
    df.loc[bad, "PROPERTYSQFT"] = np.nan

    df["BOROUGH"] = df["SUBLOCALITY"].map(BOROUGH_MAP)
    known = df.dropna(subset=["BOROUGH"])
    cent = known.groupby("BOROUGH")[["LATITUDE", "LONGITUDE"]].mean()
    unk = df["BOROUGH"].isna()
    if unk.any():
        d = np.sqrt(((df.loc[unk, ["LATITUDE", "LONGITUDE"]].values[:, None, :] - cent.values[None]) ** 2).sum(-1))
        df.loc[unk, "BOROUGH"] = cent.index[d.argmin(1)]
    log["borough_assigned_by_coords"] = int(unk.sum())
    df["TYPE_GROUP"] = df["TYPE"].map(TYPE_MAP).fillna("Other")

    lp = np.log1p(df[target]); q1, q3 = lp.quantile([.25, .75]); iqr = q3 - q1
    df = df[lp.between(q1 - 3 * iqr, q3 + 3 * iqr)]; log["after_price_outliers"] = len(df)
    print("\n=== CLEANING LOG ===", json.dumps(log, indent=2))
    return df.reset_index(drop=True)


def explore(df: pd.DataFrame, target: str) -> None:
    print("\n=== SHAPE ===", df.shape)
    print("\n=== MISSING (model features) ===\n", df[FEATURES].isna().sum())
    print("\n=== DESCRIBE ===\n", df[[target, "BEDS", "BATH", "PROPERTYSQFT"]].describe().T)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    sns.histplot(df[target], kde=True, ax=ax[0]).set_title("Price")
    sns.histplot(np.log1p(df[target]), kde=True, ax=ax[1]).set_title("log(Price)")
    plt.tight_layout(); plt.savefig(REPORTS / "target_distribution.png"); plt.close()

    num = df[[target, "BEDS", "BATH", "PROPERTYSQFT", "LATITUDE", "LONGITUDE"]]
    plt.figure(figsize=(7, 5)); sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Correlation heatmap"); plt.tight_layout()
    plt.savefig(REPORTS / "correlation_heatmap.png"); plt.close()
    print("\n=== CORRELATION WITH PRICE ===\n", num.corr()[target].drop(target).sort_values(key=abs, ascending=False))
    print("\n=== MEDIAN PRICE BY BOROUGH ===\n", df.groupby("BOROUGH")[target].median().sort_values())


def build_model(num_cols, cat_cols, log_target=True):
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])
    pipe = Pipeline([("pre", pre), ("model", LinearRegression())])
    if log_target:
        return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
    return pipe


def scores(y, p):
    return {"MedianAbsPctError": float(np.median(np.abs(p - y) / y) * 100),
            "MAE": float(mean_absolute_error(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p))}


def main(path: str, target: str) -> None:
    df = clean(load_data(path), target)
    explore(df, target)

    X, y = df[FEATURES], df[target]
    num_cols = X.select_dtypes("number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    base = build_model(num_cols, cat_cols, log_target=False).fit(X_tr, y_tr)
    print("\n=== BASELINE (raw price target) ===", json.dumps(scores(y_te, base.predict(X_te)), indent=2))

    model = build_model(num_cols, cat_cols, log_target=True).fit(X_tr, y_tr)
    pred = model.predict(X_te)
    metrics = scores(y_te, pred)
    metrics["R2_log_scale"] = float(r2_score(np.log1p(y_te), np.log1p(pred)))
    print("\n=== FINAL (log target) TEST METRICS ===", json.dumps(metrics, indent=2))

    inner = model.regressor_
    names = inner.named_steps["pre"].get_feature_names_out()
    coefs = pd.Series(inner.named_steps["model"].coef_, index=names)
    imp = coefs.reindex(coefs.abs().sort_values(ascending=False).index)
    print("\n=== FEATURES BY |coef| (log-price units) ===\n", imp)
    plt.figure(figsize=(7, 5)); imp.head(10)[::-1].plot(kind="barh")
    plt.title("Top coefficients"); plt.tight_layout(); plt.savefig(REPORTS / "feature_importance.png"); plt.close()

    plt.figure(figsize=(5, 5)); plt.scatter(y_te, pred, alpha=.4); plt.xscale("log"); plt.yscale("log")
    lim = [y_te.min(), y_te.max()]; plt.plot(lim, lim, "r--")
    plt.xlabel("Actual"); plt.ylabel("Predicted"); plt.tight_layout()
    plt.savefig(REPORTS / "actual_vs_predicted.png"); plt.close()

    meta = {
        "target": target, "metrics": metrics,
        "numeric": {c: {"min": float(X[c].min()), "max": float(X[c].max()),
                        "median": float(X[c].median())} for c in num_cols},
        "categorical": {c: sorted(X[c].dropna().astype(str).unique().tolist()) for c in cat_cols},
    }
    joblib.dump({"pipeline": model, "meta": meta}, MODELS / "house_price_model.joblib")
    print("\nSaved models/house_price_model.joblib")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/a.zip")
    ap.add_argument("--target", default="PRICE")
    a = ap.parse_args()
    main(a.data, a.target)
