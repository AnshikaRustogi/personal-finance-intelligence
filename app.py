import streamlit as st
import pandas as pd
import plotly.express as px

from src.data_processing import (
    load_expenses,
    clean_expenses,
    calculate_total_expenses,
    category_summary,
    monthly_summary
)

from src.ml_models import (
    detect_anomalies,
    forecast_expenses,
    evaluate_forecast
)


# PAGE CONFIGURATION
st.set_page_config(
    page_title="Personal Finance Intelligence",
    page_icon="💰",
    layout="wide"
)


# TITLE
st.title("💰 Personal Finance Intelligence")
st.write(
    "Track expenses, discover spending patterns "
    "and explore ML-powered insights."
)


# LOAD DATA
uploaded_file = st.file_uploader(
    "Upload your expense CSV file",
    type=["csv"]
)

try:
    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
    else:
        raw_df = load_expenses(
            "data/sample_expenses.csv"
        )

    df = clean_expenses(raw_df)

except Exception as e:
    st.error(f"Unable to load data: {e}")
    st.stop()


if df.empty:
    st.warning("No valid expense records found.")
    st.stop()

# SIDEBAR FILTERS
st.sidebar.header("🔍 Expense Filters")

# DATE FILTER
min_date = df["date"].min().date()
max_date = df["date"].max().date()

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

# CATEGORY FILTER
categories = sorted(df["category"].unique())

selected_categories = st.sidebar.multiselect(
    "Select Categories",
    options=categories,
    default=categories
)

# APPLY FILTERS
if len(date_range) == 2:
    start_date, end_date = date_range

    df = df[
        (df["date"].dt.date >= start_date) &
        (df["date"].dt.date <= end_date)
    ]

df = df[df["category"].isin(selected_categories)]

if df.empty:
    st.warning("No expenses found for the selected filters.")
    st.stop()


# EXPENSE OVERVIEW
st.subheader("📊 Expense Overview")

total = calculate_total_expenses(df)
transactions = len(df)
average = df["amount"].mean()

col1, col2, col3 = st.columns(3)

col1.metric("Total Expenses", f"₹{total:,.2f}")
col2.metric("Total Transactions", transactions)
col3.metric("Average Expense", f"₹{average:,.2f}")


st.divider()


# CATEGORY ANALYSIS
st.subheader("📁 Category-wise Expenses")

category_data = (
    category_summary(df)
    .rename("amount")
    .reset_index()
)

col1, col2 = st.columns(2)

with col1:
    bar_chart = px.bar(
        category_data,
        x="category",
        y="amount",
        color="category",
        title="Expenses by Category"
    )

    st.plotly_chart(
        bar_chart,
        use_container_width=True
    )

with col2:
    pie_chart = px.pie(
        category_data,
        names="category",
        values="amount",
        title="Spending Distribution",
        hole=0.4
    )

    st.plotly_chart(
        pie_chart,
        use_container_width=True
    )


st.divider()


# MONTHLY EXPENSES
st.subheader("📅 Monthly Expenses")

monthly_data = (
    monthly_summary(df)
    .rename("amount")
    .reset_index()
)

monthly_chart = px.bar(
    monthly_data,
    x="month",
    y="amount",
    text="amount",
    title="Monthly Spending Summary",
    labels={
        "month": "Month",
        "amount": "Expenses (₹)"
    }
)

monthly_chart.update_traces(
    texttemplate="₹%{y:,.0f}",
    textposition="outside"
)

st.plotly_chart(
    monthly_chart,
    use_container_width=True
)


st.divider()


# MONTHLY BUDGET TRACKER
st.divider()
st.subheader("💰 Monthly Budget Tracker")

budget = st.number_input(
    "Set your monthly budget (₹)",
    min_value=100,
    value=10000,
    step=500
)

total_spent = calculate_total_expenses(df)

remaining = budget - total_spent

budget_used = (total_spent / budget) * 100

col1, col2, col3 = st.columns(3)

col1.metric("Monthly Budget", f"₹{budget:,.0f}")
col2.metric("Amount Spent", f"₹{total_spent:,.0f}")
col3.metric("Remaining Budget", f"₹{remaining:,.0f}")

st.progress(min(budget_used / 100, 1.0))

st.write(f"Budget used: {budget_used:.1f}%")

if remaining < 0:
    st.error("You have exceeded your budget!")
elif budget_used >= 80:
    st.warning("You have used most of your budget.")
else:
    st.success("You are within your budget!")

# SMART FINANCIAL INSIGHTS
st.divider()
st.subheader("🤖 AI-Powered Financial Insights")

highest_category = category_data.iloc[0]["category"]
highest_amount = category_data.iloc[0]["amount"]

st.info(
    f"Your highest spending category is {highest_category}, "
    f"with expenses of ₹{highest_amount:,.2f}."
)

if remaining < 0:
    st.warning(
        "Your expenses have exceeded your monthly budget. "
        "Review your spending."
    )
elif budget_used >= 80:
    st.warning(
        "You have used more than 80% of your budget. "
        "Keep an eye on upcoming expenses."
    )
else:
    st.success(
        "Your spending is within your monthly budget. "
        "Keep tracking your expenses!"
    )

st.write(
    f"Your average transaction amount is ₹{average:,.2f}."
)


# ANOMALY DETECTION
st.subheader("🚨 Unusual Expense Detection")

anomaly_data = detect_anomalies(df)

unusual_expenses = anomaly_data[
    anomaly_data["anomaly"] == -1
]

st.metric(
    "Unusual Transactions Detected",
    len(unusual_expenses)
)

st.dataframe(
    unusual_expenses[
        [
            "date",
            "description",
            "category",
            "amount",
            "anomaly_status"
        ]
    ],
    use_container_width=True
)


st.divider()


# EXPENSE FORECASTING
st.subheader("🔮 Future Expense Forecast")

forecast_data = forecast_expenses(
    df,
    days=7
)

forecast_chart = px.line(
    forecast_data,
    x="date",
    y="predicted_expense",
    markers=True,
    title="Next 7 Days Expense Forecast",
    labels={
        "date": "Date",
        "predicted_expense": "Predicted Expense (₹)"
    }
)

st.plotly_chart(
    forecast_chart,
    use_container_width=True
)

st.dataframe(
    forecast_data,
    use_container_width=True
)

# ML MODEL EVALUATION
st.divider()
st.subheader("📈 ML Model Evaluation")

evaluation = evaluate_forecast(df)

if evaluation is not None:
    mae, rmse = evaluation

    col1, col2 = st.columns(2)

    col1.metric(
        "Mean Absolute Error (MAE)",
        f"₹{mae:.2f}"
    )

    col2.metric(
        "Root Mean Squared Error (RMSE)",
        f"₹{rmse:.2f}"
    )

    st.info(
        "Lower MAE and RMSE values generally indicate "
        "better forecasting accuracy."
    )
else:
    st.warning("Not enough data to evaluate the model.")


st.divider()

# PAYMENT METHOD ANALYSIS
st.divider()
st.subheader("💳 Payment Method Analysis")

payment_data = (
    df.groupby("payment_method")["amount"]
    .sum()
    .reset_index()
)

payment_chart = px.pie(
    payment_data,
    names="payment_method",
    values="amount",
    title="Expenses by Payment Method",
    hole=0.4
)

st.plotly_chart(
    payment_chart,
    use_container_width=True
)

st.dataframe(
    payment_data,
    use_container_width=True,
    hide_index=True
)

# TRANSACTION HISTORY
st.divider()
st.subheader("📋 Transaction History")

search = st.text_input(
    "Search transactions by description"
)

sort_option = st.selectbox(
    "Sort transactions by",
    [
        "Latest First",
        "Oldest First",
        "Highest Amount",
        "Lowest Amount"
    ]
)

history = df.copy()

# SEARCH
if search:
    history = history[
        history["description"].str.contains(
            search,
            case=False,
            na=False
        )
    ]

# SORT
if sort_option == "Latest First":
    history = history.sort_values("date", ascending=False)

elif sort_option == "Oldest First":
    history = history.sort_values("date", ascending=True)

elif sort_option == "Highest Amount":
    history = history.sort_values("amount", ascending=False)

elif sort_option == "Lowest Amount":
    history = history.sort_values("amount", ascending=True)

st.dataframe(
    history,
    use_container_width=True,
    hide_index=True
)

# DOWNLOAD REPORT
st.subheader("📥 Download Expense Report")

report = anomaly_data.to_csv(index=False)

st.download_button(
    label="Download Expense Report",
    data=report,
    file_name="expense_report.csv",
    mime="text/csv"
)


st.success(
    "Personal Finance Intelligence dashboard "
    "loaded successfully!"
)
