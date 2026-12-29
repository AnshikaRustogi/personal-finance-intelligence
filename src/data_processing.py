import pandas as pd


def load_expenses(file_path):
    df = pd.read_csv(file_path)
    return df


def clean_expenses(df):
    df = df.copy()

    df["date"] = pd.to_datetime(
        df["date"], errors="coerce"
    )

    df["amount"] = pd.to_numeric(
        df["amount"], errors="coerce"
    )

    df = df.dropna(
        subset=["date", "category", "amount"]
    )

    df = df[df["amount"] > 0]

    df["category"] = df["category"].astype(str).str.strip()

    return df


def calculate_total_expenses(df):
    return df["amount"].sum()


def category_summary(df):
    summary = df.groupby("category")["amount"].sum()
    return summary.sort_values(ascending=False)


def monthly_summary(df):
    df = df.copy()

    df["month"] = df["date"].dt.to_period("M").astype(str)

    return df.groupby("month")["amount"].sum()