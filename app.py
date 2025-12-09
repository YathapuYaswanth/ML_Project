import streamlit as st
import pandas as pd
import joblib

# -------------------------------------------------------------
# STREAMLIT – CAR PRICE PREDICTION
# -------------------------------------------------------------
st.set_page_config(page_title="Car Price Prediction", layout="centered")
st.title("🚗 Used Car Price Prediction (USD)")
st.write("Enter the car details below to get an estimated selling price based on the trained ML model.")

# Load trained model
model = joblib.load("car_price_model.joblib")

# ---------------- USER INPUTS ----------------
brand = st.selectbox("Brand", [
    "Audi", "BMW", "Kia", "Mercedes", "Volkswagen",
    "Ford", "Hyundai", "Toyota", "Nissan", "Honda"
])

year = st.number_input("Model Year", min_value=2005, max_value=2024, value=2018)
km = st.number_input("Kilometers Driven", min_value=5000, max_value=200000, value=60000)
fuel = st.selectbox("Fuel Type", ["Petrol", "Diesel", "Hybrid", "Electric"])
trans = st.selectbox("Transmission", ["Manual", "Automatic"])
owner = st.selectbox("Owner Type", ["First", "Second", "Third"])
engine = st.number_input("Engine CC", min_value=800, max_value=5000, value=1500)
power = st.number_input("Max Power (bhp)", min_value=40.0, max_value=600.0, value=120.0)
mileage = st.number_input("Mileage (kmpl)", min_value=5.0, max_value=30.0, value=18.0)
seats = st.number_input("Seats", min_value=2, max_value=7, value=5)

# ---------------- PREDICTION ----------------
if st.button("Predict Price"):
    input_df = pd.DataFrame({
        "Brand": [brand],
        "Model_Year": [year],
        "Kilometers_Driven": [km],
        "Fuel_Type": [fuel],
        "Transmission": [trans],
        "Owner_Type": [owner],
        "Engine_CC": [engine],
        "Max_Power_bhp": [power],
        "Mileage_kmpl": [mileage],
        "Seats": [seats],
        "Car_Age": [2024 - year],
    })

    predicted_price = model.predict(input_df)[0]  # already in USD (log handled inside model)

    st.success(f"💰 Estimated Selling Price: **${predicted_price:,.2f}**")
    st.caption("Note: This price is estimated based on the trends in the dataset, not actual market listings.")
