
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load course summary
data = pd.read_csv("course_summary.csv")

# 1. Top 10 courses by enrollment
top_courses = data.sort_values(
    by="Total_Enrollments", ascending=False
).head(10)

plt.figure(figsize=(10, 5))
sns.barplot(data=top_courses, x="Total_Enrollments", y="CourseName")
plt.title("Top 10 Courses by Enrollment")
plt.xlabel("Total Enrollments")
plt.ylabel("Course Name")
plt.tight_layout()
plt.savefig("top_courses.png")
plt.show()

# 2. Course revenue comparison
top_revenue = data.sort_values(
    by="Total_Revenue", ascending=False
).head(10)

plt.figure(figsize=(10, 5))
sns.barplot(data=top_revenue, x="Total_Revenue", y="CourseName")
plt.title("Top 10 Courses by Revenue")
plt.xlabel("Total Revenue")
plt.ylabel("Course Name")
plt.tight_layout()
plt.savefig("top_revenue.png")
plt.show()

print("EDA completed successfully!")
