"""
Product Review Sentiment Classifier (positive / negative)

1. Put the downloaded zip next to this script and set ZIP_PATH below.
2. Run:  python review_sentiment.py
"""
import re
import zipfile

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# ---------------- SETTINGS (edit these) ----------------
ZIP_PATH = "archive.zip"   # your downloaded zip (or a .csv file)
TEXT_COL = None    # e.g. "Review Text"; None = auto-detect
LABEL_COL = None   # e.g. "Rating";      None = auto-detect
# -------------------------------------------------------


# 1. LOAD ---------------------------------------------------------------
def read_data(path):
    if path.lower().endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            csv_name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
            print("Reading", csv_name)
            with z.open(csv_name) as f:
                return pd.read_csv(f)
    return pd.read_csv(path)


def find_column(df, keywords, skip=None):
    for key in keywords:
        for col in df.columns:
            if col != skip and key in col.lower():
                return col
    raise ValueError(f"Can't find a column for {keywords}. Columns: {list(df.columns)}. Set TEXT_COL / LABEL_COL.")


def to_label(value):
    """Star rating -> 1 (positive: 4-5), 0 (negative: 1-2), None (3 = neutral, dropped)."""
    text = str(value).lower()
    if "positive" in text:
        return 1
    if "negative" in text:
        return 0
    match = re.search(r"\d+\.?\d*", text)
    if not match:
        return None
    rating = float(match.group())
    return 1 if rating >= 4 else 0 if rating <= 2 else None


# 2. CLEAN --------------------------------------------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<[^>]+>|http\S+", " ", text)   # remove HTML tags and URLs
    text = re.sub(r"[^a-z\s']", " ", text)          # keep letters only
    return re.sub(r"\s+", " ", text).strip()


def main():
    df = read_data(ZIP_PATH)
    print("Columns:", list(df.columns))
    text_col = TEXT_COL or find_column(df, ["review_text", "review text", "text", "content", "review"])
    label_col = LABEL_COL or find_column(df, ["rating", "star", "sentiment", "label", "score"], skip=text_col)
    print(f"Using text='{text_col}', label='{label_col}'")

    data = pd.DataFrame({"review": df[text_col], "label": df[label_col].map(to_label)})
    data = data.dropna()
    data["label"] = data["label"].astype(int)
    data["clean"] = data["review"].apply(clean_text)
    data = data[data["clean"] != ""].drop_duplicates(subset="clean")
    print(f"{len(data)} reviews | positive: {data['label'].sum()} | negative: {(data['label'] == 0).sum()}")

    # 3. SPLIT + TRAIN ---------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        data["clean"], data["label"], test_size=0.2, random_state=42, stratify=data["label"]
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    model.fit(X_train, y_train)

    # 4. EVALUATE --------------------------------------------------------
    pred = model.predict(X_test)
    print(f"\nAccuracy: {accuracy_score(y_test, pred):.4f}")
    print(f"F1-score: {f1_score(y_test, pred):.4f}\n")
    print(classification_report(y_test, pred, target_names=["negative", "positive"]))

    # Predict new reviews
    for review in ["Great quality, works perfectly. Love it!", "Broke after two days. Total waste of money."]:
        label = "POSITIVE" if model.predict([clean_text(review)])[0] == 1 else "NEGATIVE"
        print(f"[{label}] {review}")


if __name__ == "__main__":
    main()