import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
import matplotlib.pyplot as plt
import joblib

# ── Load & prepare data ──────────────────────────────────────
housing = fetch_california_housing()
df = pd.DataFrame(housing.data, columns=housing.feature_names)
df['Price'] = housing.target
df = df[df['Price'] < 5.0]

df['RoomsPerPerson'] = df['AveRooms'] / df['AveOccup']
df['BedroomRatio']   = df['AveBedrms'] / df['AveRooms']
df['PeoplePerHouse'] = df['Population'] / df['AveOccup']

features = [
    'MedInc', 'HouseAge', 'AveRooms', 'AveBedrms',
    'Population', 'AveOccup', 'Latitude', 'Longitude',
    'RoomsPerPerson', 'BedroomRatio', 'PeoplePerHouse'
]

X = df[features]
y = df['Price']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ── 1. Tune XGBoost with GridSearchCV ────────────────────────
# This tries different combinations and finds the best settings
print("Tuning XGBoost... (this takes 1-2 minutes)")

param_grid = {
    'n_estimators': [100, 200],
    'max_depth':    [3, 5, 7],
    'learning_rate':[0.05, 0.1],
}

grid_search = GridSearchCV(
    XGBRegressor(random_state=42, verbosity=0),
    param_grid,
    cv=3,
    scoring='r2',
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print(f"\nBest settings found: {grid_search.best_params_}")

# ── 2. Evaluate the tuned model ──────────────────────────────
best_model = grid_search.best_estimator_
preds = best_model.predict(X_test)

mae  = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2   = r2_score(y_test, preds)

print(f"\n── Tuned XGBoost Results ──")
print(f"  MAE:  {mae:.4f}  (avg error in $100k)")
print(f"  RMSE: {rmse:.4f}")
print(f"  R²:   {r2:.4f}")
print(f"\n  Improvement over base XGBoost: +{(r2 - 0.806):.4f}")

# ── 3. Feature importance chart ──────────────────────────────
importance = pd.Series(
    best_model.feature_importances_, index=features
).sort_values(ascending=True)

plt.figure(figsize=(8, 5))
importance.plot(kind='barh', color='steelblue')
plt.title('Feature Importance — What drives house prices?')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('feature_importance.png')
plt.show()
print("\n✅ Saved: feature_importance.png")

# ── 4. Save the model for the web app ───────────────────────
joblib.dump(best_model, 'model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("✅ Saved: model.pkl and scaler.pkl")