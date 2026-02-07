import os
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import RandomForestRegressor

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(BASE_DIR, "data", "processed", "daily_waste_with_policy.csv")

df = pd.read_csv(data_path)

city = "Boralesgamuwa UC"
city_df = df[df['area'] == city]

features = [
    'year', 'month', 'day', 'day_of_week',
    'plastic_ban', 'awareness_campaign', 'fine_amount'
]

X = city_df[features]
y = city_df['net_weight_kg']

split = int(len(city_df) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

preds = model.predict(X_test)
mae = mean_absolute_error(y_test, preds)

print(f"Policy-aware MAE for {city}: {mae:.2f} kg")

# Copy last test sample
baseline = X_test.copy()

# Scenario 1: No policies
baseline[['plastic_ban', 'awareness_campaign', 'fine_amount']] = 0
no_policy_pred = model.predict(baseline).mean()

# Scenario 2: Strong policy
policy_on = X_test.copy()
policy_on['plastic_ban'] = 1
policy_on['awareness_campaign'] = 1
policy_on['fine_amount'] = 1000
policy_on_pred = model.predict(policy_on).mean()

print("Avg predicted waste (NO policy):", no_policy_pred)
print("Avg predicted waste (POLICY ON):", policy_on_pred)
print("Estimated reduction:", no_policy_pred - policy_on_pred)
