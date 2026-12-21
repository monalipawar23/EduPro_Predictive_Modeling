
import pandas as pd

# Load dataset
file_path = "data/EduPro_Dataset.xlsx"

users = pd.read_excel(file_path, sheet_name="Users")
teachers = pd.read_excel(file_path, sheet_name="Teachers")
courses = pd.read_excel(file_path, sheet_name="Courses")
transactions = pd.read_excel(file_path, sheet_name="Transactions")

# Convert transaction date into date format
transactions["TransactionDate"] = pd.to_datetime(
    transactions["TransactionDate"], errors="coerce"
)

# Remove duplicate records
users = users.drop_duplicates()
teachers = teachers.drop_duplicates()
courses = courses.drop_duplicates()
transactions = transactions.drop_duplicates()

# Check missing values
print("\nMissing Values:")
print(transactions.isnull().sum())

# Remove rows with missing important values
transactions = transactions.dropna(
    subset=["CourseID", "TransactionDate", "Amount"]
)

# Remove invalid negative amounts
transactions = transactions[transactions["Amount"] >= 0]

# Display cleaned dataset information
print("\n========== CLEANED DATASET ==========")
print("Users:", users.shape)
print("Teachers:", teachers.shape)
print("Courses:", courses.shape)
print("Transactions:", transactions.shape)

print("\nData cleaning completed successfully!")

# Merge Transactions with Courses
merged_data = pd.merge(
    transactions,
    courses,
    on="CourseID",
    how="left"
)

# Calculate course demand and revenue
course_summary = merged_data.groupby(
    ["CourseID", "CourseName", "CourseCategory"]
).agg(
    Total_Enrollments=("TransactionID", "count"),
    Total_Revenue=("Amount", "sum")
).reset_index()

# Display course summary
print("\n========== COURSE DEMAND AND REVENUE ==========")
print(course_summary.head(10))

# Category-wise revenue
category_revenue = merged_data.groupby(
    "CourseCategory"
)["Amount"].sum().reset_index()

print("\n========== CATEGORY-WISE REVENUE ==========")
print(category_revenue)

# Save results
course_summary.to_csv("course_summary.csv", index=False)
category_revenue.to_csv("category_revenue.csv", index=False)

print("\nCourse demand and revenue calculated successfully!")

# Create monthly revenue and enrollment dataset

merged_data["TransactionDate"] = pd.to_datetime(
    merged_data["TransactionDate"]
)

merged_data["Month"] = (
    merged_data["TransactionDate"].dt.to_period("M")
)

monthly_data = merged_data.groupby("Month").agg(
    Total_Enrollments=("TransactionID", "count"),
    Total_Revenue=("Amount", "sum")
).reset_index()

monthly_data["Month"] = monthly_data["Month"].astype(str)

# Save monthly dataset
monthly_data.to_csv("monthly_data.csv", index=False)

print("\n========== MONTHLY DATA ==========")
print(monthly_data)

print("\nMonthly dataset created successfully!")
