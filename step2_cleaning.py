import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing

# Load data
housing = fetch_california_housing()
df = pd.DataFrame(housing.data, columns=housing.feature_names)
df['Price'] = housing.target

# ── 1. Check for missing values ──────────────────────────────
print("Missing values in each column:")
print(df.isnull().sum())

# ── 2. Check for duplicates ──────────────────────────────────
print(f"\nDuplicate rows: {df.duplicated().sum()}")

# ── 3. Price distribution ────────────────────────────────────
plt.figure(figsize=(8, 4))
sns.histplot(df['Price'], bins=50, color='steelblue')
plt.title('House Price Distribution')
plt.xlabel('Price (x $100,000)')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('price_distribution.png')
plt.show()
print("Chart saved: price_distribution.png")

# ── 4. Correlation heatmap ───────────────────────────────────
plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Feature Correlations')
plt.tight_layout()
plt.savefig('correlation_heatmap.png')
plt.show()
print("Chart saved: correlation_heatmap.png")

# ── 5. Top features correlated with Price ────────────────────
print("\nHow strongly each feature correlates with Price:")
print(df.corr()['Price'].sort_values(ascending=False))