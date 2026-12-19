"""Streamlit UI. Run: streamlit run app.py"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="House Price Predictor", page_icon="🏠")
st.title("🏠 House Price Prediction")

MODEL_PATH = Path("models/house_price_model.joblib")


@st.cache_resource
def load():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error("Model not found. Run `python train.py` first.")
    st.stop()

bundle = load()
pipe, meta = bundle["pipeline"], bundle["meta"]

st.sidebar.header("Model performance (test set)")
st.sidebar.metric("R²", f"{meta['metrics']['R2']:.3f}")
st.sidebar.metric("MAE", f"{meta['metrics']['MAE']:,.0f}")
st.sidebar.metric("RMSE", f"{meta['metrics']['RMSE']:,.0f}")

st.subheader("Property features")
inputs = {}
cols = st.columns(2)
for i, (name, r) in enumerate(meta["numeric"].items()):
    with cols[i % 2]:
        is_int = float(r["min"]).is_integer() and float(r["max"]).is_integer()
        if is_int:
            inputs[name] = st.number_input(name, int(r["min"]), int(r["max"]), int(r["median"]))
        else:
            inputs[name] = st.number_input(name, float(r["min"]), float(r["max"]), float(r["median"]))
for name, options in meta["categorical"].items():
    inputs[name] = st.selectbox(name, options)

if st.button("Predict price", type="primary"):
    pred = float(pipe.predict(pd.DataFrame([inputs]))[0])
    st.success(f"Estimated price: {pred:,.2f}")
    st.caption("Estimate from a Linear Regression model; it reflects only the training data.")
