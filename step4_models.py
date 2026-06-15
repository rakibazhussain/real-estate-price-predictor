import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

# ── Load & prepare data (same as step 3) ────────────────────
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

# ── 1. Split data into train and test sets ───────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
print(f"Training rows: {len(X_train)}")
print(f"Testing rows:  {len(X_test)}")

# ── 2. Define a helper to evaluate each model ────────────────
def evaluate(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae  = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2   = r2_score(y_test, preds)
    print(f"\n{name}")
    print(f"  MAE:  {mae:.4f}  (avg error in $100k)")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R²:   {r2:.4f}  (1.0 = perfect)")
    return preds, r2

# ── 3. Train 3 models and compare ───────────────────────────
print("\n── Model Results ──────────────────────────────")

_, r2_lr = evaluate("Linear Regression",
    LinearRegression(), X_train, X_test, y_train, y_test)

_, r2_rf = evaluate("Random Forest",
    RandomForestRegressor(n_estimators=100, random_state=42),
    X_train, X_test, y_train, y_test)

xgb_model = XGBRegressor(n_estimators=100, random_state=42, verbosity=0)
xgb_preds, r2_xgb = evaluate("XGBoost",
    xgb_model, X_train, X_test, y_train, y_test)

# ── 4. Bar chart comparing R² scores ────────────────────────
models = ['Linear Regression', 'Random Forest', 'XGBoost']
scores = [r2_lr, r2_rf, r2_xgb]

plt.figure(figsize=(8, 4))
bars = plt.bar(models, scores, color=['steelblue', 'seagreen', 'coral'])
plt.ylim(0, 1)
plt.ylabel('R² Score (higher = better)')
plt.title('Model Comparison')
for bar, score in zip(bars, scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f'{score:.3f}', ha='center', fontsize=11)
plt.tight_layout()
plt.savefig('model_comparison.png')
plt.show()
print("\n✅ Saved: model_comparison.png")