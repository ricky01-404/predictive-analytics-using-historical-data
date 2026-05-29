import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# -----------------------------
# LOAD DATASET
# -----------------------------

df = pd.read_csv("sales_data.csv")

print("\nFirst 5 Rows:")
print(df.head())

# -----------------------------
# DATASET INFORMATION
# -----------------------------

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# -----------------------------
# CHECK MISSING VALUES
# -----------------------------

print("\nMissing Values:")
print(df.isnull().sum())

# -----------------------------
# VISUALIZE SALES TREND
# -----------------------------

plt.figure(figsize=(10,5))

plt.plot(df["Month"], df["Sales"], marker='o')

plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales")

plt.grid(True)

# Save graph
plt.savefig("output/sales_trend.png")

plt.show()

# -----------------------------
# PREPARE DATA FOR ML
# -----------------------------

X = df[["Month"]]
y = df["Sales"]

# -----------------------------
# SPLIT DATA
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# TRAIN MODEL
# -----------------------------

model = LinearRegression()

model.fit(X_train, y_train)

# -----------------------------
# MAKE PREDICTIONS
# -----------------------------

predictions = model.predict(X_test)

print("\nPredictions:")
print(predictions)

# -----------------------------
# EVALUATE MODEL
# -----------------------------

mse = mean_squared_error(y_test, predictions)

r2 = r2_score(y_test, predictions)

print("\nModel Evaluation:")

print("Mean Squared Error:", mse)

print("R2 Score:", r2)

# -----------------------------
# FUTURE PREDICTION
# -----------------------------

future_month = np.array([[101]])

future_sales = model.predict(future_month)

print("\nPredicted Sales for Month 101:")

print(future_sales[0])

# -----------------------------
# VISUALIZE PREDICTION
# -----------------------------

plt.figure(figsize=(12,6))

# Actual sales data
plt.scatter(
    df["Month"],
    df["Sales"],
    label="Actual Sales"
)

# Regression prediction line
plt.plot(
    df["Month"],
    model.predict(X),
    linewidth=3,
    label="Prediction Line"
)

# Future prediction point
plt.scatter(
    101,
    future_sales[0],
    s=150,
    marker='X',
    label="Future Prediction"
)

# Titles and labels
plt.title("Sales Forecast Prediction")

plt.xlabel("Month")

plt.ylabel("Sales")

plt.legend()

plt.grid(True)

# Save image BEFORE show
plt.savefig("prediction_graph.png")

print("\nPrediction graph saved successfully!")

# Show graph
plt.show(block=True)