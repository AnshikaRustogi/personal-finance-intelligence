# 💰 Personal Finance Intelligence

An interactive expense tracking and analysis dashboard built using Python, Machine Learning and Streamlit.

## 🚀 Live Demo

[Click here to explore Personal Finance Intelligence](https://personal-finance-intelligence-imgzr5s5dymbvs7frw2nre.streamlit.app/)

## 📌 Project Overview

Personal Finance Intelligence helps users track their expenses, understand spending patterns and explore machine-learning-based insights through an interactive dashboard.

## ✨ Features

- Expense tracking and overview
- Category-wise expense analysis
- Monthly expense summary
- Interactive date and category filters
- Monthly budget tracker
- Unusual expense detection using Isolation Forest
- Expense forecasting using Linear Regression
- ML model evaluation using MAE and RMSE
- Payment method analysis
- Transaction search and sorting
- Downloadable expense reports

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Plotly

## 📂 Project Structure

```text
personal finance intelligence/
│
├── data/
│   ├── sample_expenses.csv
│   └── training_data.csv
│
├── models/
│
├── src/
│   ├── __init__.py
│   ├── data_processing.py
│   └── ml_models.py
│
├── app.py
├── requirements.txt
└── README.md
```

## 🚀 How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/AnshikaRustogi/personal-finance-intelligence.git
```

### 2. Open the project folder

```bash
cd personal-finance-intelligence
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment on Windows

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
python -m streamlit run app.py
```

## 🤖 Machine Learning

### 1. Isolation Forest

Used to identify unusual expense transactions based on spending patterns.

### 2. Linear Regression

Used to demonstrate daily expense forecasting.

### 3. Model Evaluation

MAE and RMSE are used to evaluate forecasting errors on held-out data.

## ⚠️ Limitations

The current forecasting model uses a small sample dataset. Its predictions are for demonstration and should not be treated as reliable financial forecasts. Unusual expense detection identifies statistical outliers, not fraud.

## 👩‍💻 Author

**Anshika Rustogi**

[GitHub Repository](https://github.com/AnshikaRustogi/personal-finance-intelligence)