
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
from pathlib import Path

# PAGE CONFIG
st.set_page_config(
    page_title="EduPro Analytics",
    page_icon="🎓",
    layout="wide"
)

BASE = Path(__file__).resolve().parent.parent

# DARK PROFESSIONAL THEME
st.markdown("""
<style>
.stApp {
    background: #0B1120;
    color: #F1F5F9;
}

header[data-testid="stHeader"],
[data-testid="stToolbar"] {
    background: #0B1120 !important;
}

[data-testid="stSidebar"] {
    background: #111C30 !important;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

h1, h2, h3, p, label {
    color: #F1F5F9 !important;
}

[data-testid="stMetric"] {
    background: #172641;
    border: 1px solid #334B70;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] {
    color: #CBD5E1 !important;
}

[data-testid="stMetricValue"] {
    color: #38BDF8 !important;
}

[data-testid="stAlert"] {
    background: #172641 !important;
    border: 1px solid #3B82F6 !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid #334B70;
    border-radius: 10px;
}

hr {
    border-color: #334155 !important;
}
</style>
""", unsafe_allow_html=True)

# LOAD DATA
@st.cache_data
def load_data():
    courses = pd.read_csv(BASE / "course_summary.csv")
    categories = pd.read_csv(BASE / "category_revenue.csv")
    monthly = pd.read_csv(BASE / "monthly_data.csv")
    users = pd.read_excel(
        BASE / "data" / "EduPro_Dataset.xlsx",
        sheet_name="Users"
    )
    return courses, categories, monthly, users

# LOAD TRAINED MODELS
@st.cache_resource
def load_models():
    enrollment = joblib.load(
        BASE / "models" / "enrollment_model.pkl"
    )
    revenue = joblib.load(
        BASE / "models" / "revenue_model.pkl"
    )
    return enrollment, revenue

try:
    courses, categories, monthly, users = load_data()
    enrollment_model, revenue_model = load_models()
except Exception as e:
    st.error(f"File loading error: {e}")
    st.stop()

# CALCULATIONS
total_users = len(users)
total_courses = courses["CourseID"].nunique()
total_enrollments = int(courses["Total_Enrollments"].sum())
total_revenue = courses["Total_Revenue"].sum()

next_month = pd.DataFrame({"MonthNumber": [13]})

pred_enrollments = max(
    0, enrollment_model.predict(next_month)[0]
)
pred_revenue = max(
    0, revenue_model.predict(next_month)[0]
)

# SIDEBAR
st.sidebar.markdown(
    "<h1>🎓 EduPro</h1>",
    unsafe_allow_html=True
)
st.sidebar.caption("PREDICTIVE ANALYTICS PLATFORM")
st.sidebar.divider()

page = st.sidebar.radio(
    "MAIN MENU",
    [
        "Overview",
        "Enrollment Analytics",
        "Revenue Analytics",
        "Course Performance",
        "Future Prediction",
        "About Project"
    ]
)

st.sidebar.divider()

# STATUS BOXES
st.sidebar.markdown("""
<div style="background:#123D37;color:#6EE7B7;
padding:14px;border-radius:9px;margin-bottom:10px;
font-weight:600;">
● Dataset Connected
</div>
<div style="background:#172D4A;color:#7DD3FC;
padding:14px;border-radius:9px;font-weight:600;">
● ML Models Loaded
</div>
""", unsafe_allow_html=True)

st.sidebar.divider()
st.sidebar.caption("EduPro Predictive Modeling")
st.sidebar.caption("Academic Project | 2026")

# HEADER
st.title("EduPro Analytics Dashboard")
st.caption("Course Demand & Revenue Forecasting Platform")
st.divider()

# CHART STYLE
def chart_style(fig):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111C30",
        plot_bgcolor="#111C30",
        font_color="#E2E8F0",
        height=400,
        margin=dict(l=20, r=20, t=55, b=30)
    )
    return fig

# TABLE FUNCTION - COMPATIBLE VERSION
def show_table(data):
    st.dataframe(
        data,
        use_container_width=True,
        hide_index=True
    )

# OVERVIEW
if page == "Overview":

    st.subheader("Executive Overview")

    a, b, c, d = st.columns(4)
    a.metric("Total Users", f"{total_users:,}")
    b.metric("Total Courses", f"{total_courses:,}")
    c.metric("Enrollments", f"{total_enrollments:,}")
    d.metric("Total Revenue", f"₹{total_revenue:,.0f}")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Monthly Enrollments")
        fig = px.line(
            monthly,
            x="Month",
            y="Total_Enrollments",
            markers=True
        )
        fig.update_traces(line_color="#38BDF8")
        st.plotly_chart(
            chart_style(fig),
            use_container_width=True
        )

    with right:
        st.subheader("Category Revenue")
        fig = px.pie(
            categories,
            names="CourseCategory",
            values="Amount",
            hole=0.5
        )
        st.plotly_chart(
            chart_style(fig),
            use_container_width=True
        )

    st.subheader("Top Performing Courses")
    show_table(courses.nlargest(5, "Total_Enrollments"))

# ENROLLMENT ANALYTICS
elif page == "Enrollment Analytics":

    st.subheader("Enrollment Analytics")

    fig = px.bar(
        monthly,
        x="Month",
        y="Total_Enrollments",
        text_auto=True
    )
    fig.update_traces(marker_color="#3B82F6")

    st.plotly_chart(
        chart_style(fig),
        use_container_width=True
    )

    a, b = st.columns(2)
    a.metric("Total Enrollments", f"{total_enrollments:,}")
    b.metric(
        "Average Monthly Enrollments",
        round(monthly["Total_Enrollments"].mean())
    )

    show_table(monthly)

# REVENUE ANALYTICS
elif page == "Revenue Analytics":

    st.subheader("Revenue Analytics")

    fig = px.area(
        monthly,
        x="Month",
        y="Total_Revenue",
        markers=True
    )
    fig.update_traces(line_color="#34D399")

    st.plotly_chart(
        chart_style(fig),
        use_container_width=True
    )

    fig = px.bar(
        categories,
        x="CourseCategory",
        y="Amount",
        color="Amount"
    )

    st.plotly_chart(
        chart_style(fig),
        use_container_width=True
    )

    st.metric("Total Revenue", f"₹{total_revenue:,.2f}")
    show_table(monthly)

# COURSE PERFORMANCE
elif page == "Course Performance":

    st.subheader("Course Performance")

    options = sorted(
        courses["CourseCategory"].dropna().unique()
    )

    selected = st.multiselect(
        "Select Category",
        options,
        default=options
    )

    filtered = courses[
        courses["CourseCategory"].isin(selected)
    ]

    if not filtered.empty:

        left, right = st.columns(2)

        with left:
            fig = px.bar(
                filtered.nlargest(10, "Total_Enrollments"),
                x="Total_Enrollments",
                y="CourseName",
                orientation="h",
                title="Top Courses by Enrollment"
            )
            st.plotly_chart(
                chart_style(fig),
                use_container_width=True
            )

        with right:
            fig = px.bar(
                filtered.nlargest(10, "Total_Revenue"),
                x="Total_Revenue",
                y="CourseName",
                orientation="h",
                title="Top Courses by Revenue"
            )
            st.plotly_chart(
                chart_style(fig),
                use_container_width=True
            )

        show_table(filtered)

    else:
        st.warning("No courses found.")

# FUTURE PREDICTION
elif page == "Future Prediction":

    st.subheader("Future Prediction Center")
    st.caption("Linear Regression Based Forecasting")

    a, b = st.columns(2)

    a.metric(
        "Predicted Enrollments",
        f"{round(pred_enrollments):,}"
    )
    b.metric(
        "Predicted Revenue",
        f"₹{pred_revenue:,.2f}"
    )

    st.info("Forecast for Month 13 using trained Linear Regression models.")

    st.write("Training data: First 9 months")
    st.write("Testing data: Last 3 months")
    st.write("Prediction period: Next month")

    st.warning(
        "The evaluation R² scores are negative. "
        "These predictions are experimental estimates "
        "and have limited reliability."
    )

# ABOUT PROJECT
elif page == "About Project":

    st.subheader("About EduPro")

    st.write("""
    EduPro is a predictive analytics project for an online
    learning platform. It analyzes historical course enrollment
    and revenue data to understand business trends and forecast
    future performance.
    """)

    st.subheader("Technologies Used")
    st.write("""
    - Python
    - Pandas
    - Scikit-learn
    - Streamlit
    - Plotly
    - Excel
    """)

    st.subheader("Project Objectives")
    st.write("""
    1. Analyze course enrollment.
    2. Identify popular courses.
    3. Analyze category-wise revenue.
    4. Predict future course demand.
    5. Forecast future revenue.
    """)

    st.info("Machine Learning Algorithm: Linear Regression")

# FOOTER
st.divider()

st.markdown(
    "<center style='color:#94A3B8;'>"
    "EDUPRO | PREDICTIVE ANALYTICS PLATFORM | 2026"
    "</center>",
    unsafe_allow_html=True
)
