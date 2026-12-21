
import pandas as pd
import joblib
import os

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load monthly dataset
data = pd.read_csv("monthly_data.csv")

# Create month number
data["MonthNumber"] = range(1, len(data) + 1)

X = data[["MonthNumber"]]

# Targets
y_enrollment = data["Total_Enrollments"]
y_revenue = data["Total_Revenue"]

# Use first 9 months for training
X_train = X.iloc[:9]
X_test = X.iloc[9:]

y_enrollment_train = y_enrollment.iloc[:9]
y_enrollment_test = y_enrollment.iloc[9:]

y_revenue_train = y_revenue.iloc[:9]
y_revenue_test = y_revenue.iloc[9:]

# Train enrollment model
enrollment_model = LinearRegression()
enrollment_model.fit(X_train, y_enrollment_train)

# Train revenue model
revenue_model = LinearRegression()
revenue_model.fit(X_train, y_revenue_train)

# Evaluate models on last 3 months
enrollment_predictions = enrollment_model.predict(X_test)
revenue_predictions = revenue_model.predict(X_test)

print("\n========== MODEL EVALUATION ==========")

print("\nEnrollment MAE:",
      mean_absolute_error(y_enrollment_test, enrollment_predictions))

print("Enrollment R2 Score:",
      r2_score(y_enrollment_test, enrollment_predictions))

print("\nRevenue MAE:",
      mean_absolute_error(y_revenue_test, revenue_predictions))

print("Revenue R2 Score:",
      r2_score(y_revenue_test, revenue_predictions))

# Train final models using all available data
enrollment_model.fit(X, y_enrollment)
revenue_model.fit(X, y_revenue)

# Save models
os.makedirs("models", exist_ok=True)

joblib.dump(enrollment_model, "models/enrollment_model.pkl")
joblib.dump(revenue_model, "models/revenue_model.pkl")

print("\nBoth models trained and saved successfully!")
