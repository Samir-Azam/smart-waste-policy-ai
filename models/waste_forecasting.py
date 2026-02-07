import os
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import RandomForestRegressor

# Get project root directory safely
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

data_path = os.path.join(
    BASE_DIR, "data", "processed", "daily_waste_ml_ready.csv"
)

df = pd.read_csv(data_path)

# Focus on one city
city = "Boralesgamuwa UC"
city_df = df[df['area'] == city]

# Features & target
X = city_df[['year', 'month', 'day', 'day_of_week']]
y = city_df['net_weight_kg']

# Time-based train-test split
split = int(len(city_df) * 0.8)

X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# Train model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)
model.fit(X_train, y_train)

# Evaluate
preds = model.predict(X_test)
mae = mean_absolute_error(y_test, preds)

print(f"MAE for {city}: {mae:.2f} kg")
