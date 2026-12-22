# Data Science Mini Projects

Three Python projects covering regression, text classification, and exploratory data analysis, plus a Streamlit app.

| Project | Task | Tools |
|---|---|---|
| [House Price Prediction System](#1-house-price-prediction-system) | Regression + web app | scikit-learn, Streamlit |
| [Amazon Review Sentiment Classifier](#2-amazon-review-sentiment-classifier) | Text classification | scikit-learn (TF-IDF, Logistic Regression) |
| [Sales Data Analysis](#3-sales-data-analysis) | Cleaning, analysis, charts | Pandas, Matplotlib |

## Repository structure
```
.
├── README.md
├── requirements.txt
├── house_price/
│   ├── app.py
│   ├── train.py
│   ├── data/              # a.zip (NY housing dataset)
│   ├── models/
│   └── reports/
├── review_sentiment/
│   ├── review_sentiment.py
│   └── archive.zip        # reviews dataset
└── sales_analysis/
    ├── sales_analysis.py
    └── Sales Analysis Dataset.zip
```

## Setup
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Requirements: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`, `streamlit`.

---

## 1. House Price Prediction System

An end-to-end app that estimates New York property prices from property features.

**Dataset:** Kaggle `NY-House-Dataset.csv` (about 4,800 listings), read directly from `data/a.zip`.
**Inputs:** property type group, borough, bedrooms, bathrooms, square footage. **Target:** `PRICE`.

**Pipeline**
- Cleaning: removed duplicates, a price equal to 2,147,483,647 (32-bit integer maximum, treated as a placeholder), rows with more than 15 bedrooms or bathrooms, and extreme price outliers (IQR rule on log-price)
- Treated the repeated square-footage filler value and 65535 as missing, then imputed with the median inside the model pipeline
- Mapped `SUBLOCALITY` to five boroughs, assigning unmapped neighborhood names to the nearest borough by coordinates
- Linear Regression trained on log-price; predictions are returned in dollars
- Model saved with `joblib` and loaded by the Streamlit app

**Run**
```bash
cd house_price
python train.py --data data/a.zip --target PRICE
streamlit run app.py
```

**Results** (20% test split, `random_state=42`)

| Model | Median % error | R² (dollars) | R² (log price) |
|---|---|---|---|
| Linear Regression, raw price | 76.9% | 0.42 | not computed |
| Linear Regression, log price (used) | 30.0% | about 0 | 0.63 |

The log model predicts typical listings much better, but its dollar-scale R² is dominated by a few very expensive listings. Results come from a single split.

**Deployment:** push the repository (including `models/house_price_model.joblib`) to GitHub and create an app on Streamlit Community Cloud pointing to `app.py`. If model loading fails with a version error, pin `scikit-learn` to the version used for training.

---

## 2. Amazon Review Sentiment Classifier

Classifies product reviews as positive or negative.

**How it works**
- Reads the first CSV inside `archive.zip` and auto-detects the review text and rating columns (override with `TEXT_COL` / `LABEL_COL` at the top of the script)
- Labels: 4–5 stars positive, 1–2 stars negative, 3-star reviews dropped
- Text cleaning: lowercase, remove HTML tags and URLs, keep letters only, drop empty and duplicate reviews
- TF-IDF (unigrams and bigrams, English stop words removed) feeding a Logistic Regression with balanced class weights, in a scikit-learn `Pipeline`
- 80/20 stratified train/test split

**Run**
```bash
cd review_sentiment
python review_sentiment.py
```

**Results** (19,565 reviews, about 72% negative)
- Accuracy: 0.947
- F1-score: 0.905

Because the data is imbalanced, check the per-class precision and recall in the printed classification report as well as overall accuracy.

---

## 3. Sales Data Analysis

Loads, cleans, and analyzes sales data, then produces charts and a summary of key insights.

**How it works**
- Reads a single CSV, a folder of CSVs, or a `.zip` archive and combines them with Pandas
- Cleaning: strips column names, removes empty rows, converts amount, profit, and quantity to numbers, parses dates by trying several formats and keeping the best match, drops rows missing key fields, removes duplicates
- Expected columns (editable in the `COLS` dictionary): Order ID, Amount, Profit, Quantity, Category, Sub-Category, PaymentMode, Order Date, State, City
- Analysis: monthly sales and profit, top products by sales and units, sales by city, category performance, sales by payment mode

**Run**
```bash
cd sales_analysis
python sales_analysis.py --data "Sales Analysis Dataset.zip"
python sales_analysis.py --data Sales_Data        # folder of CSVs
python sales_analysis.py --demo                   # generated sample data
python sales_analysis.py --no-show                # save charts without opening windows
```

**Outputs**
- `output/all_sales_cleaned_<date>.csv`: the cleaned dataset
- `Charts_<date>/`: monthly sales and profit, top products by sales, top products by units, sales by city, sales and profit by category, sales by payment mode
- Key insights printed to the console: totals, margin, order count, average order value, best and worst months, top product, top city, top payment mode

---

## Skills demonstrated
Data cleaning, exploratory analysis, feature engineering, regression and text classification, model evaluation, model persistence, Streamlit app development, and reproducible command-line scripts.
