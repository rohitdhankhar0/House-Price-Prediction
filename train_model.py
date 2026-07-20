# ==========================================
# House Price Prediction - Model Training
# ==========================================

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# -----------------------------
# Load Dataset
# -----------------------------

df = pd.read_csv("dataset/Housing.csv")

print("Dataset Loaded Successfully!\n")

# -----------------------------
# Display Dataset Information
# -----------------------------

print(df.head())

print("\nShape of Dataset:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

# -----------------------------
# Encode Categorical Columns
# -----------------------------

# Convert categorical values into numbers

binary_mapping = {
    "yes": 1,
    "no": 0
}

df["mainroad"] = df["mainroad"].map(binary_mapping)
df["guestroom"] = df["guestroom"].map(binary_mapping)
df["basement"] = df["basement"].map(binary_mapping)
df["hotwaterheating"] = df["hotwaterheating"].map(binary_mapping)
df["airconditioning"] = df["airconditioning"].map(binary_mapping)
df["prefarea"] = df["prefarea"].map(binary_mapping)

furnishing_mapping = {
    "furnished": 2,
    "semi-furnished": 1,
    "unfurnished": 0
}

df["furnishingstatus"] = df["furnishingstatus"].map(furnishing_mapping)

print("\nCategorical Columns Encoded Successfully!")

# -----------------------------
# Features and Target
# -----------------------------

X = df.drop("price", axis=1)
y = df["price"]

# -----------------------------
# Train-Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# Train Model
# -----------------------------

model = LinearRegression()

model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

# -----------------------------
# Prediction
# -----------------------------

y_pred = model.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n========== Model Performance ==========")
print(f"Mean Absolute Error : {mae:.2f}")
print(f"Mean Squared Error  : {mse:.2f}")
print(f"R² Score            : {r2:.4f}")

# -----------------------------
# Save Model
# -----------------------------

joblib.dump(model, "model/house_price_model.pkl")

print("\nModel Saved Successfully!")