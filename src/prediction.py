
import joblib
import pandas as pd

# Load trained models
enrollment_model = joblib.load("models/enrollment_model.pkl")
revenue_model = joblib.load("models/revenue_model.pkl")

# Predict next month (January 2026)
next_month = pd.DataFrame({"MonthNumber": [13]})

# Make predictions
predicted_enrollments = enrollment_model.predict(next_month)[0]
predicted_revenue = revenue_model.predict(next_month)[0]

print("\n========== EDUPRO FUTURE PREDICTION ==========")

print("Predicted Enrollments:",
      round(max(0, predicted_enrollments)))

print("Predicted Revenue:",
      round(max(0, predicted_revenue), 2))

print("\nPrediction completed successfully!")
