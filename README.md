# 🏠 California House Price Predictor

A machine learning web app that predicts California house prices using XGBoost.

## Results
- **Model:** XGBoost (tuned)
- **R² Score:** 0.815
- **Mean Absolute Error:** $27,940

## Features Used
- Median Income, House Age, Rooms, Bedrooms
- Population, Location (Lat/Long)
- Engineered: Rooms Per Person, Bedroom Ratio, People Per House

## Tech Stack
- Python, pandas, numpy
- scikit-learn, XGBoost
- Streamlit (web app)

## How to Run
```bash
pip install -r requirements.txt
python step5_tuning.py
streamlit run app.py
```

## Project Structure
- `step1_explore.py` — Load & explore data
- `step2_cleaning.py` — Clean & visualize data
- `step3_features.py` — Feature engineering
- `step4_models.py` — Train & compare models
- `step5_tuning.py` — Tune best model
- `app.py` — Streamlit web app