import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler

# Load data
housing = fetch_california_housing()
df = pd.DataFrame(housing.data, columns=housing.feature_names)
df['Price'] = housing.target

# ── 1. Create new features ───────────────────────────────────
# These are combinations that might help the model think smarter

df['RoomsPerPerson']   = df['AveRooms'] / df['AveOccup']      # spaciousness
df['BedroomRatio']     = df['AveBedrms'] / df['AveRooms']     # bedroom proportion
df['PeoplePerHouse']   = df['Population'] / df['AveOccup']    # density

print("New features added:")
print(df[['RoomsPerPerson', 'BedroomRatio', 'PeoplePerHouse']].head())

# ── 2. Remove outliers ───────────────────────────────────────
# Prices capped at 5.0 ($500k) are artificial — remove them
before = len(df)
df = df[df['Price'] < 5.0]
after = len(df)
print(f"\nRows removed (outliers): {before - after}")
print(f"Rows remaining: {after}")

# ── 3. Scale the features ────────────────────────────────────
# ML models work better when all numbers are on a similar scale

features = [
    'MedInc', 'HouseAge', 'AveRooms', 'AveBedrms',
    'Population', 'AveOccup', 'Latitude', 'Longitude',
    'RoomsPerPerson', 'BedroomRatio', 'PeoplePerHouse'
]

X = df[features]
y = df['Price']

scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=features)

print("\nScaled features (first 3 rows):")
print(X_scaled.head(3))

# ── 4. Save processed data ───────────────────────────────────
X_scaled['Price'] = y.values
X_scaled.to_csv('processed_data.csv', index=False)
print("\n✅ Saved: processed_data.csv")
print(f"Final dataset shape: {X_scaled.shape}")