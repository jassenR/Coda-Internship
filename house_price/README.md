# House Price Prediction System
1. Put your dataset at `data/housing.csv` (one row per property, one price column).
2. `pip install -r requirements.txt`
3. `python train.py --data data/housing.csv --target <your_price_column>`
   -> prints EDA, metrics; saves plots to `reports/` and model to `models/`
4. `streamlit run app.py`
5. Deploy: push this folder (incl. `models/house_price_model.joblib`) to GitHub,
   then create an app on Streamlit Community Cloud pointing to `app.py`.
