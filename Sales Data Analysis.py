"""
Product Review Sentiment Classifier (positive / negative)

Usage:
    python review_sentiment.py                      # runs on a built-in demo dataset
    python review_sentiment.py --csv reviews.csv    # your own data

CSV format: two columns -> `review` (text) and `label` (1 = positive, 0 = negative,
or the strings "positive"/"negative").
"""
import argparse
import random
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


# ---------------------------------------------------------------- 1. LOAD DATA
def make_demo_data(n_per_class=300, seed=42):
    """Small synthetic dataset so the script runs without downloads."""
    rng = random.Random(seed)
    pos_open = ["Absolutely love this", "Great quality", "Works perfectly", "Highly recommend this",
                "Very happy with", "Excellent value", "Fantastic", "Impressed by"]
    neg_open = ["Terrible quality", "Complete waste of money", "Very disappointed with", "Stopped working",
                "Do not buy this", "Awful", "Poorly made", "Regret buying"]
    pos_mid = ["the battery lasts all day", "it arrived fast and well packaged", "the build feels solid",
               "setup was easy", "customer service was helpful", "it looks beautiful", "it exceeded my expectations"]
    neg_mid = ["it broke after two days", "the battery dies within an hour", "it arrived damaged",
               "the instructions were confusing", "customer service ignored me", "it feels cheap and flimsy",
               "it does not match the description"]
    pos_end = ["Would buy again!", "Five stars.", "Worth every peso.", "Love it.", "Great purchase."]
    neg_end = ["Would not buy again.", "One star.", "Total waste.", "Returning it.", "Not worth the price."]
    rows = []
    for _ in range(n_per_class):
        rows.append((f"{rng.choice(pos_open)}, {rng.choice(pos_mid)}. {rng.choice(pos_end)}", 1))
        rows.append((f"{rng.choice(neg_open)}, {rng.choice(neg_mid)}. {rng.choice(neg_end)}", 0))
    return pd.DataFrame(rows, columns=["review", "label"]).sample(frac=1, random_state=seed)


def load_data(csv_path=None):
    if csv_path is None:
        return make_demo_data()
    df = pd.read_csv(csv_path)
    df = df[["review", "label"]].dropna()
    if df["label"].dtype == object:
        df["label"] = df["label"].str.lower().map({"positive": 1, "negative": 0})
    return df.dropna().astype({"label": int})


# --------------------------------------------------------------- 2. CLEAN TEXT
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)          # strip HTML tags
    text = re.sub(r"http\S+|www\.\S+", " ", text)  # strip URLs
    text = re.sub(r"[^a-z\s']", " ", text)         # keep letters only
    return re.sub(r"\s+", " ", text).strip()


# ------------------------------------------------------- 3. TRAIN + EVALUATE
def build_model():
    # TF-IDF turns text into numeric features (unigrams + bigrams)
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000)),
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", help="Path to CSV with `review` and `label` columns")
    args = parser.parse_args()

    df = load_data(args.csv)
    df["clean"] = df["review"].apply(clean_text)
    df = df[df["clean"].str.len() > 0].drop_duplicates(subset="clean")
    print(f"Loaded {len(df)} reviews | positive: {df['label'].sum()} | negative: {(df['label'] == 0).sum()}")

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    model = build_model()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("\n=== Evaluation (test set) ===")
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"F1-score : {f1_score(y_test, y_pred):.4f}")
    print("\nConfusion matrix [rows=true, cols=pred] (neg, pos):")
    print(confusion_matrix(y_test, y_pred))
    print("\n" + classification_report(y_test, y_pred, target_names=["negative", "positive"]))

    # ---------------------------------------------- predict on new reviews
    new_reviews = [
        "Great quality, the battery lasts all day. Love it.",
        "It broke after two days, total waste of money.",
        "Setup was easy and it looks beautiful!",
        "Very disappointed, it feels cheap and arrived damaged.",
    ]
    probs = model.predict_proba([clean_text(r) for r in new_reviews])[:, 1]
    print("=== Predictions on new reviews ===")
    for review, p in zip(new_reviews, probs):
        label = "POSITIVE" if p >= 0.5 else "NEGATIVE"
        print(f"[{label}] (P(pos)={p:.2f}) {review}")


if __name__ == "__main__":
    main()