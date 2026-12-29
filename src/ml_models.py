
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# MODEL 1: Expense Anomaly Detection
def detect_anomalies(df):

    df = df.copy()

    # Select expense amount for analysis
    X = df[["amount"]]

    # Create Isolation Forest model
    model = IsolationForest(
        contamination=0.10,
        random_state=42
    )

    # Train the model
    model.fit(X)

    # Predict unusual expenses
    predictions = model.predict(X)

    # -1 means unusual, 1 means normal
    df["anomaly"] = predictions

    df["anomaly_status"] = df["anomaly"].map({
        1: "Normal",
        -1: "Unusual Expense"
    })

    return df


# MODEL 2: Expense Forecasting
def forecast_expenses(df, days=7):

    df = df.copy()

    # Convert date into proper format
    df["date"] = pd.to_datetime(df["date"])

    # Calculate daily expenses
    daily_expenses = (
        df.groupby("date")["amount"]
        .sum()
        .reset_index()
    )

    # Fill dates with no transactions with zero spending
    date_range = pd.date_range(
        start=daily_expenses["date"].min(),
        end=daily_expenses["date"].max(),
        freq="D"
    )

    daily_expenses = (
        daily_expenses.set_index("date")
        .reindex(date_range, fill_value=0)
        .rename_axis("date")
        .reset_index()
    )

    # Create numerical day values
    daily_expenses["day_number"] = range(
        len(daily_expenses)
    )

    X = daily_expenses[["day_number"]]
    y = daily_expenses["amount"]

    # Create and train Linear Regression model
    model = LinearRegression()
    model.fit(X, y)

    # Predict future days
    future_days = pd.DataFrame({
        "day_number": range(
            len(daily_expenses),
            len(daily_expenses) + days
        )
    })

    predictions = model.predict(future_days)

    # Spending cannot be negative
    predictions = predictions.clip(min=0)

    future_dates = pd.date_range(
        start=daily_expenses["date"].max()
        + pd.Timedelta(days=1),
        periods=days
    )

    forecast = pd.DataFrame({
        "date": future_dates,
        "predicted_expense": predictions
    })

    return forecast

def evaluate_forecast(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    daily = (
        df.groupby("date")["amount"]
        .sum()
        .reset_index()
    )

    date_range = pd.date_range(
        daily["date"].min(),
        daily["date"].max(),
        freq="D"
    )

    daily = (
        daily.set_index("date")
        .reindex(date_range, fill_value=0)
        .rename_axis("date")
        .reset_index()
    )

    if len(daily) < 5:
        return None

    daily["day_number"] = range(len(daily))

    split = int(len(daily) * 0.8)

    X_train = daily[["day_number"]].iloc[:split]
    y_train = daily["amount"].iloc[:split]

    X_test = daily[["day_number"]].iloc[split:]
    y_test = daily["amount"].iloc[split:]

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    predictions = np.clip(predictions, 0, None)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    return mae, rmse