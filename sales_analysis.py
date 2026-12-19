"""
Sales Data Analysis
-------------------
1. Load and combine CSV files (from a zip, folder or single file) with Pandas
2. Clean the data (missing values, bad types, dates, duplicates)
3. Analyze monthly sales, top-selling products, and sales by city
4. Create charts with Matplotlib

Usage:
    python sales_analysis.py                            # uses the default path in main()
    python sales_analysis.py --data "Sales Analysis Dataset.zip"
    python sales_analysis.py --data Sales_Data          # folder of CSVs
    python sales_analysis.py --demo                     # generate sample data

Expected columns (edit COLS below if yours are named differently):
    Order ID, Amount, Profit, Quantity, Category, Sub-Category,
    PaymentMode, Order Date, State, City
"""

import argparse
import io
import os
import zipfile
from datetime import datetime
from typing import Iterable, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_DIR = "output"
CHARTS_ROOT = "."   # where the Charts_<date> folder is created ("." = current folder)

# Column names in YOUR dataset. If yours are named differently, change only
# the right-hand side. "Sub-Category" is treated as the product.
COLS = {
    "order_id": "Order ID",
    "sales": "Amount",
    "profit": "Profit",
    "qty": "Quantity",
    "category": "Category",
    "product": "Sub-Category",
    "payment": "PaymentMode",
    "date": "Order Date",
    "state": "State",
    "city": "City",
}


# --------------------------------------------------------------------------
# Dataset reader: reads a .zip, a folder, or a single file into one DataFrame
# --------------------------------------------------------------------------
DEFAULT_EXTENSIONS = (".csv", ".tsv", ".json", ".jsonl")
_ENCODINGS = ("utf-8", "utf-8-sig", "latin-1")  # tried in order


def _clean_ext(name: str) -> str:
    """Extension ignoring a trailing .gz  (reviews.jsonl.gz -> .jsonl)."""
    name = name.lower()
    if name.endswith(".gz"):
        name = name[:-3]
    return os.path.splitext(name)[1]


def _parse(raw: bytes, name: str, **kwargs) -> pd.DataFrame:
    """Parse raw bytes of one file into a DataFrame, based on its extension."""
    ext = _clean_ext(name)
    compression = "gzip" if name.lower().endswith(".gz") else None

    if ext in (".json", ".jsonl"):
        # Amazon review dumps are usually JSON Lines (one record per line)
        try:
            return pd.read_json(io.BytesIO(raw), lines=True, compression=compression, **kwargs)
        except ValueError:
            return pd.read_json(io.BytesIO(raw), compression=compression, **kwargs)

    sep = "\t" if ext == ".tsv" else ","
    last_err: Optional[Exception] = None
    for enc in _ENCODINGS:
        try:
            return pd.read_csv(io.BytesIO(raw), sep=sep, encoding=enc,
                               compression=compression, **kwargs)
        except UnicodeDecodeError as e:
            last_err = e
    raise last_err  # type: ignore[misc]


def _is_data_member(name: str, extensions: Iterable[str]) -> bool:
    base = os.path.basename(name)
    if name.endswith("/") or not base:                    # directory entry
        return False
    if name.startswith("__MACOSX") or base.startswith("."):  # macOS junk / hidden
        return False
    return _clean_ext(base) in extensions


def list_dataset_files(path: str, extensions: Iterable[str] = DEFAULT_EXTENSIONS) -> List[str]:
    """Return the data files that read_dataset() would load."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            return sorted(n for n in zf.namelist() if _is_data_member(n, extensions))
    if os.path.isdir(path):
        found = []
        for root, _, files in os.walk(path):
            for f in files:
                full = os.path.join(root, f)
                if _is_data_member(full, extensions):
                    found.append(full)
        return sorted(found)
    return [path]


def read_dataset(path: str,
                 extensions: Iterable[str] = DEFAULT_EXTENSIONS,
                 add_source: bool = False,
                 verbose: bool = True,
                 **read_kwargs) -> pd.DataFrame:
    """
    Load and concatenate every data file found at `path`.

    path        : .zip file, folder, or single data file
    extensions  : which file types to include
    add_source  : add a 'source_file' column with each row's origin file
    read_kwargs : passed to pd.read_csv / pd.read_json (e.g. nrows=1000, usecols=[...])
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Path not found: {path}")

    extensions = tuple(e.lower() for e in extensions)
    frames: List[pd.DataFrame] = []

    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            members = sorted(n for n in zf.namelist() if _is_data_member(n, extensions))
            if not members:
                raise ValueError(f"No {extensions} files found inside '{path}'")
            if verbose:
                print(f"Reading {len(members)} file(s) from zip '{os.path.basename(path)}'")
            for name in members:
                df = _parse(zf.read(name), name, **read_kwargs)
                if add_source:
                    df["source_file"] = os.path.basename(name)
                frames.append(df)
    else:
        files = list_dataset_files(path, extensions)
        if not files:
            raise ValueError(f"No {extensions} files found in '{path}'")
        if verbose:
            print(f"Reading {len(files)} file(s) from '{path}'")
        for f in files:
            with open(f, "rb") as fh:
                df = _parse(fh.read(), f, **read_kwargs)
            if add_source:
                df["source_file"] = os.path.basename(f)
            frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    if verbose:
        print(f"Combined shape: {combined.shape}")
    return combined


# --------------------------------------------------------------------------
# 0. Optional demo data (same layout as the real dataset; values are made up)
# --------------------------------------------------------------------------
def make_demo_data(folder: str, rows: int = 1200, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    os.makedirs(folder, exist_ok=True)
    catalog = {
        "Electronics": ["Phones", "Printers", "Electronic Games"],
        "Clothing": ["Saree", "Stole", "Trousers"],
        "Furniture": ["Chairs", "Tables", "Bookcases"],
    }
    places = [("Mumbai", "Maharashtra"), ("Pune", "Maharashtra"), ("Delhi", "Delhi"),
              ("Chennai", "Tamil Nadu"), ("Indore", "Madhya Pradesh"), ("Kolkata", "West Bengal")]
    modes = ["COD", "UPI", "Credit Card", "Debit Card", "EMI"]
    start = pd.Timestamp("2018-04-01")

    cols = ["Order ID", "Amount", "Profit", "Quantity", "Category", "Sub-Category",
            "PaymentMode", "Order Date", "CustomerName", "State", "City", "Year-Month"]
    recs = []
    for i in range(rows):
        cat = list(catalog)[int(rng.integers(len(catalog)))]
        sub = catalog[cat][int(rng.integers(3))]
        city, state = places[int(rng.integers(len(places)))]
        amount = round(float(rng.uniform(50, 3000)), 2)
        profit = round(amount * float(rng.uniform(-0.2, 0.35)), 2)
        d = start + pd.Timedelta(days=int(rng.integers(0, 365)))
        recs.append([f"B-{25000 + i}", amount, profit, int(rng.integers(1, 8)), cat, sub,
                     modes[int(rng.integers(len(modes)))], d.strftime("%d-%m-%Y"),
                     f"Customer {i % 300}", state, city, d.strftime("%b-%y")])
    df = pd.DataFrame(recs, columns=cols)
    df.loc[len(df)] = [np.nan] * len(cols)          # a blank row, like real exports
    df.to_csv(os.path.join(folder, "orders.csv"), index=False)


# --------------------------------------------------------------------------
# 1. Load + combine
# --------------------------------------------------------------------------
def load_data(source: str) -> pd.DataFrame:
    """source can be a folder of CSVs, a single CSV, or a .zip archive."""
    return read_dataset(source, extensions=(".csv",))


# --------------------------------------------------------------------------
# 2. Clean
# --------------------------------------------------------------------------
DATE_FORMATS = ["%d-%m-%Y", "%d/%m/%Y", "%Y-%m-%d", "%m/%d/%Y",
                "%d-%m-%y", "%d-%b-%y", "%m/%d/%y %H:%M"]


def _to_num(s: pd.Series) -> pd.Series:
    """Numbers from text, ignoring commas and currency symbols."""
    return pd.to_numeric(s.astype(str).str.replace(r"[^\d.\-]", "", regex=True),
                         errors="coerce")


def parse_dates(s: pd.Series) -> pd.Series:
    """Try common formats and keep the one that parses the most rows."""
    s = s.astype(str).str.strip()
    best, best_fmt, best_n = None, None, -1
    for fmt in DATE_FORMATS:
        p = pd.to_datetime(s, format=fmt, errors="coerce")
        if p.notna().sum() > best_n:
            best, best_fmt, best_n = p, fmt, p.notna().sum()
    if best_n < 0.5 * len(s):   # none of the known formats fit: let pandas infer
        best = pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=True)
        best_fmt = "inferred (day first)"
    print(f"Date format used: {best_fmt}  "
          f"({best.notna().sum():,} of {len(s):,} dates parsed)")
    return best


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()

    missing = [v for v in COLS.values() if v not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}\n"
                       f"Columns in your data: {list(df.columns)}\n"
                       f"Edit COLS at the top of the script to match.")

    start = len(df)
    print("\nMissing values before cleaning:")
    print(df.isna().sum().to_string())

    # Use short internal names from here on
    df = df.rename(columns={v: k for k, v in COLS.items()})

    df = df.dropna(how="all")                        # fully blank rows
    df = df[df["date"].astype(str) != COLS["date"]]  # header rows repeated inside files

    for c in ("sales", "profit", "qty"):
        df[c] = _to_num(df[c])
    for c in ("category", "product", "payment", "state", "city", "order_id"):
        df[c] = df[c].astype(str).str.strip().replace({"nan": np.nan, "": np.nan})
    df["date"] = parse_dates(df["date"])

    df = df.dropna(subset=["order_id", "sales", "profit", "qty", "date",
                           "product", "city"])
    df = df.drop_duplicates()
    df["qty"] = df["qty"].astype(int)

    print(f"\nRows: {start:,} -> {len(df):,} after cleaning "
          f"({start - len(df):,} removed)")
    print(f"Date range: {df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d}")
    return df.reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df["month"] = df["date"].dt.to_period("M")           # keeps year + month apart
    df["city_state"] = df["city"] + " (" + df["state"].fillna("?") + ")"
    return df


# --------------------------------------------------------------------------
# 3. Analysis
# --------------------------------------------------------------------------
def analyze(df: pd.DataFrame) -> dict:
    return {
        "monthly": df.groupby("month").agg(Sales=("sales", "sum"), Profit=("profit", "sum")),
        "products": df.groupby("product").agg(Quantity=("qty", "sum"),
                                              Revenue=("sales", "sum"),
                                              Profit=("profit", "sum")),
        "categories": df.groupby("category").agg(Sales=("sales", "sum"),
                                                 Profit=("profit", "sum")),
        "cities": df.groupby("city_state")["sales"].sum().sort_values(ascending=False),
        "payment": df.groupby("payment")["sales"].sum().sort_values(ascending=False),
        "period": f"{df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d}",
    }


def print_insights(df: pd.DataFrame, r: dict) -> None:
    m, p, c = r["monthly"], r["products"], r["cities"]
    total_sales, total_profit = df["sales"].sum(), df["profit"].sum()

    print("\n" + "=" * 60)
    print("KEY INSIGHTS")
    print("=" * 60)
    print(f"Total sales:        {total_sales:,.2f}")
    print(f"Total profit:       {total_profit:,.2f}  "
          f"({total_profit / total_sales:.1%} margin)")
    print(f"Total orders:       {df['order_id'].nunique():,}")
    print(f"Avg order value:    {df.groupby('order_id')['sales'].sum().mean():,.2f}")
    print(f"Best month:         {m['Sales'].idxmax()} ({m['Sales'].max():,.0f})")
    print(f"Worst month:        {m['Sales'].idxmin()} ({m['Sales'].min():,.0f})")
    print(f"Top product (qty):  {p['Quantity'].idxmax()} ({p['Quantity'].max():,} units)")
    print(f"Top product (sales):{p['Revenue'].idxmax()} ({p['Revenue'].max():,.0f})")
    print(f"Most profitable:    {p['Profit'].idxmax()} ({p['Profit'].max():,.0f})")
    print(f"Top city:           {c.index[0]} ({c.iloc[0]:,.0f})")
    print(f"Top payment mode:   {r['payment'].index[0]}")

    print("\nTop 5 products by sales:")
    print(p.sort_values("Revenue", ascending=False).head(5).round(2).to_string())
    print("\nSales and profit by category:")
    print(r["categories"].sort_values("Sales", ascending=False).round(2).to_string())


# --------------------------------------------------------------------------
# 4. Charts
# --------------------------------------------------------------------------
def save_chart(fig, name: str, r: dict, folder: str, stamp: datetime) -> None:
    """Save a chart with the date in the file name and printed on the image."""
    fig.text(0.99, 0.005, f"Generated {stamp:%Y-%m-%d %H:%M}  |  Data: {r['period']}",
             ha="right", va="bottom", fontsize=8, color="gray")
    fig.savefig(os.path.join(folder, f"{name}_{stamp:%Y-%m-%d}.png"), dpi=150)


def create_chart_folder() -> str:
    """Create (if needed) a folder named Charts_YYYY-MM-DD and return its path."""
    folder = os.path.join(CHARTS_ROOT, f"Charts_{datetime.now():%Y-%m-%d}")
    os.makedirs(folder, exist_ok=True)
    return folder


def make_charts(r: dict, folder: str, stamp: datetime, show: bool = True) -> None:
    thousands = lambda x, _: f"{x / 1000:,.0f}K"

    # Monthly sales and profit
    m = r["monthly"]
    labels = [str(p) for p in m.index]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(labels, m["Sales"], color="#2a6fdb", label="Sales")
    ax.plot(labels, m["Profit"], "o-", color="#d62728", label="Profit")
    step = max(1, len(labels) // 12)
    ax.set_xticks(range(0, len(labels), step))
    ax.set_xticklabels(labels[::step], rotation=45, ha="right")
    ax.set(title="Monthly Sales and Profit", xlabel="Month", ylabel="Amount")
    ax.yaxis.set_major_formatter(thousands)
    ax.legend()
    fig.tight_layout()
    save_chart(fig, "monthly_sales", r, folder, stamp)

    # Top products (Sub-Category) by sales
    p = r["products"].sort_values("Revenue").tail(10)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(p.index, p["Revenue"], color="#e07a1f")
    ax.set(title="Top Products by Sales", xlabel="Sales")
    ax.xaxis.set_major_formatter(thousands)
    fig.tight_layout()
    save_chart(fig, "top_products", r, folder, stamp)

    # Units sold per product
    q = r["products"].sort_values("Quantity").tail(10)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(q.index, q["Quantity"], color="#9467bd")
    ax.set(title="Top Products by Units Sold", xlabel="Units")
    fig.tight_layout()
    save_chart(fig, "top_products_units", r, folder, stamp)

    # Sales by city
    c = r["cities"].head(10).sort_values()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(c.index, c.values, color="#2ca02c")
    ax.set(title="Sales by City (Top 10)", xlabel="Sales")
    ax.xaxis.set_major_formatter(thousands)
    fig.tight_layout()
    save_chart(fig, "sales_by_city", r, folder, stamp)

    # Sales and profit by category
    cat = r["categories"].sort_values("Sales", ascending=False)
    x = np.arange(len(cat))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - 0.2, cat["Sales"], 0.4, label="Sales", color="#2a6fdb")
    ax.bar(x + 0.2, cat["Profit"], 0.4, label="Profit", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(cat.index)
    ax.set(title="Sales and Profit by Category", ylabel="Amount")
    ax.yaxis.set_major_formatter(thousands)
    ax.legend()
    fig.tight_layout()
    save_chart(fig, "category_sales_profit", r, folder, stamp)

    # Sales by payment mode
    pay = r["payment"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(pay.index, pay.values, color="#17becf")
    ax.set(title="Sales by Payment Mode", ylabel="Sales")
    ax.yaxis.set_major_formatter(thousands)
    fig.tight_layout()
    save_chart(fig, "sales_by_payment", r, folder, stamp)

    print(f"\nCharts saved to '{folder}'")
    if show:
        plt.show()


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Sales data analysis")
    ap.add_argument("--data", "--data-dir", dest="data", default="Sales Analysis Dataset.zip",
                    help="Folder of CSVs, a single CSV, or a .zip")
    ap.add_argument("--demo", action="store_true", help="Generate sample data first")
    ap.add_argument("--no-show", action="store_true", help="Save charts without opening windows")
    args = ap.parse_args()

    if args.demo:
        args.data = "Sales_Data_demo"
        make_demo_data(args.data)
        print(f"Demo data written to '{args.data}'")

    df = load_data(args.data)
    df = clean_data(df)
    df = add_features(df)

    stamp = datetime.now()
    folder = create_chart_folder()                  # Charts_YYYY-MM-DD, created automatically
    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(os.path.join(OUT_DIR, f"all_sales_cleaned_{stamp:%Y-%m-%d}.csv"), index=False)

    results = analyze(df)
    print_insights(df, results)
    make_charts(results, folder, stamp, show=not args.no_show)


if __name__ == "__main__":
    main()