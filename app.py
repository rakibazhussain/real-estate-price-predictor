import streamlit as st
import numpy as np
import joblib
import os

# ── Load saved model and scaler ──────────────────────────────
base_dir = os.path.dirname(os.path.abspath(__file__))
model  = joblib.load(os.path.join(base_dir, 'model.pkl'))
scaler = joblib.load(os.path.join(base_dir, 'scaler.pkl'))

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="California House Price Predictor",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 California House Price Predictor")
st.markdown("Adjust the sliders below to predict a house price.")

# ── Sidebar inputs ───────────────────────────────────────────
st.sidebar.header("House Features")

med_inc     = st.sidebar.slider("Median Income (x$10k)",     0.5,  15.0,  5.0)
house_age   = st.sidebar.slider("House Age (years)",          1,    52,    20)
ave_rooms   = st.sidebar.slider("Average Rooms",              1.0,  10.0,  5.0)
ave_bedrms  = st.sidebar.slider("Average Bedrooms",           1.0,  5.0,   1.0)
population  = st.sidebar.slider("Neighborhood Population",    3,    3500,  1000)
ave_occup   = st.sidebar.slider("Average Occupants",          1.0,  6.0,   3.0)
latitude    = st.sidebar.slider("Latitude",                   32.5, 42.0,  37.0)
longitude   = st.sidebar.slider("Longitude",                 -124.0,-114.0,-119.0)

# ── Compute engineered features ──────────────────────────────
rooms_per_person  = ave_rooms / ave_occup
bedroom_ratio     = ave_bedrms / ave_rooms
people_per_house  = population / ave_occup

# ── Predict ──────────────────────────────────────────────────
features = np.array([[
    med_inc, house_age, ave_rooms, ave_bedrms,
    population, ave_occup, latitude, longitude,
    rooms_per_person, bedroom_ratio, people_per_house
]])

features_scaled = scaler.transform(features)
prediction      = model.predict(features_scaled)[0]
price_usd       = prediction * 100_000

# ── Display result ───────────────────────────────────────────
st.markdown("---")
col1, col2 = st.columns(2)

with col1:
    st.metric("Predicted Price", f"${price_usd:,.0f}")

with col2:
    if prediction < 1.5:
        st.success("Budget range")
    elif prediction < 3.0:
        st.info("Mid range")
    else:
        st.warning("Premium range")

# ── Feature summary table ────────────────────────────────────
st.markdown("---")
st.subheader("Your inputs at a glance")

st.table({
    "Feature": [
        "Median Income", "House Age", "Avg Rooms", "Avg Bedrooms",
        "Population", "Avg Occupants", "Latitude", "Longitude"
    ],
    "Value": [
        f"${med_inc*10:.0f}k", f"{house_age} yrs", f"{ave_rooms}",
        f"{ave_bedrms}", f"{population}", f"{ave_occup}",
        f"{latitude}°N", f"{longitude}°W"
    ]
})

st.markdown("---")
st.caption("Model: XGBoost · Trained on California Housing Dataset · R² = 0.815")