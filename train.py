# PricePulse - dynamic pricing model
# Run with: python train.py

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# xgboost is optional
try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None

CATEGORIES = ["electronics", "fashion", "grocery", "home", "toys", "books"]

# (min cost, max cost) for each category
COST_RANGE = {
    "electronics": (200, 900),
    "fashion": (15, 90),
    "grocery": (2, 20),
    "home": (20, 250),
    "toys": (8, 60),
    "books": (4, 25),
}

FEATURES = ["category_code", "cost", "competitor_price", "demand",
            "inventory", "month", "is_weekend"]


def make_data(n=20000):
    rng = np.random.default_rng(1)
    rows = []

    for i in range(n):
        category = rng.choice(CATEGORIES)
        low, high = COST_RANGE[category]
        cost = rng.uniform(low, high)
        competitor_price = cost * rng.uniform(1.1, 1.6)
        demand = rng.uniform(0, 100)         # demand index, 0 to 100
        inventory = rng.integers(0, 500)
        month = rng.integers(1, 13)
        is_weekend = rng.integers(0, 2)

        # the "right" price: start from the competitor price, then
        # go up when demand is high or stock is low, and the opposite
        change = 1 + 0.002 * (demand - 50) - 0.0004 * (inventory - 250)
        if month in (10, 11, 12):            # festive season
            change += 0.05
        if is_weekend == 1:
            change += 0.01
        price = competitor_price * change
        price = price + rng.normal(0, competitor_price * 0.02)   # noise
        price = max(price, cost * 1.05)      # never sell below cost + 5%

        rows.append([category, cost, competitor_price, demand,
                     inventory, month, is_weekend, price])

    columns = ["category", "cost", "competitor_price", "demand",
               "inventory", "month", "is_weekend", "optimal_price"]
    df = pd.DataFrame(rows, columns=columns)
    return df


def add_codes(df):
    # label encoding: category name -> number
    df = df.copy()
    df["category_code"] = df["category"].map(CATEGORIES.index)
    return df


def train_model():
    df = add_codes(make_data())
    X = df[FEATURES]
    y = df["optimal_price"]

    # 70% train, 15% validation, 15% test
    X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.3, random_state=1)
    X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, test_size=0.5, random_state=1)

    models = {
        "Random Forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=3,
                                               random_state=1, n_jobs=-1),
    }
    if XGBRegressor is not None:
        models["XGBoost"] = XGBRegressor(n_estimators=300, max_depth=5,
                                         learning_rate=0.05, random_state=1)
    else:
        print("XGBoost not installed, skipping")

    best_name = None
    best_model = None
    best_mae = 999999

    for name, model in models.items():
        model.fit(X_train, y_train)
        mae = mean_absolute_error(y_val, model.predict(X_val))
        print(name, "- validation MAE:", round(mae, 2))
        if mae < best_mae:
            best_name = name
            best_model = model
            best_mae = mae

    pred = best_model.predict(X_test)
    results = {
        "mae": mean_absolute_error(y_test, pred),
        "r2": r2_score(y_test, pred),
        # what if we just copied the competitor price?
        "baseline_mae": mean_absolute_error(y_test, X_test["competitor_price"]),
        # average error as a percent of the price
        "mape": float(np.mean(np.abs(pred - y_test) / y_test) * 100),
    }

    importance = pd.Series(best_model.feature_importances_, index=FEATURES)

    return {"name": best_name, "model": best_model,
            "results": results, "importance": importance}


def recommend_price(data, row, competitor_weight=0.0):
    """row is a dict with the feature values (category as text).
    competitor_weight 0.3 means 30% competitor price + 70% model price."""
    row = dict(row)
    row["category_code"] = CATEGORIES.index(row["category"])
    X = pd.DataFrame([row])[FEATURES]

    model_price = float(data["model"].predict(X)[0])
    price = (1 - competitor_weight) * model_price + competitor_weight * row["competitor_price"]

    # keep a minimum margin of 5% over cost
    return max(price, row["cost"] * 1.05)


if __name__ == "__main__":
    data = train_model()
    r = data["results"]

    print("\nBest model:", data["name"])
    print("MAE:", round(r["mae"], 2))
    print("Baseline MAE (copy competitor):", round(r["baseline_mae"], 2))
    print("Average error:", round(r["mape"], 2), "%")
    print("R2:", round(r["r2"], 3))

    joblib.dump(data, "model.joblib")
    print("Model saved")
