from pathlib import Path
import streamlit as st
from sales_forecasting.predict import predict_sales

st.set_page_config(page_title="Sales Revenue Predictor", page_icon="📈", layout="centered")
st.title("Sales Revenue Prediction")
st.caption("Internship project | Machine learning decision-support demonstration")
st.info("This model was trained on synthetic demonstration data. Predictions are illustrative, not business forecasts.")

with st.form("prediction_form"):
    c1, c2 = st.columns(2)
    with c1:
        order_date = st.date_input("Order date")
        product = st.selectbox("Product category", ["Electronics", "Home Appliances", "Fashion", "Groceries", "Beauty", "Sports"])
        region = st.selectbox("Region", ["North", "South", "East", "West", "Central"])
        channel = st.selectbox("Sales channel", ["Online", "Retail Store", "Distributor"])
        segment = st.selectbox("Customer segment", ["New", "Returning", "Loyal", "Corporate"])
    with c2:
        quantity = st.number_input("Quantity", min_value=1, max_value=10000, value=2)
        unit_price = st.number_input("Unit price", min_value=1.0, value=1500.0, step=100.0)
        discount = st.slider("Discount", 0.0, 0.40, 0.05, 0.01)
        marketing = st.number_input("Marketing spend", min_value=0.0, value=500.0, step=100.0)
    submitted = st.form_submit_button("Predict sales revenue", use_container_width=True)

if submitted:
    try:
        result = predict_sales(order_date, product, region, channel, segment, quantity, unit_price, discount, marketing)
        st.metric("Predicted sales revenue", f"₹{result:,.2f}")
    except FileNotFoundError:
        st.error("Model not found. First run: python -m sales_forecasting.pipeline_runner")
