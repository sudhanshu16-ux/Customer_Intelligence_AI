# Customer Intelligence AI

A Python and Streamlit project for exploring customer data, grouping customers and trying a basic churn prediction model.

I built this project to practise data analysis and machine learning. The dashboard uses a synthetic dataset of 500 customers, so the results are for demonstration and not for real business decisions.

## Live app

[Open the Streamlit app](https://customerintelligenceai-ch2d5dgdamaeqftn6x7v5d.streamlit.app/)

## Screenshots

### Customer overview
![Customer overview dashboard](customer-overview-kpi-dashboard.png)

### Active and churned customers
![Active versus churned customers](active-vs-churned-customers.png)

### Customer segments
![Customer segmentation chart](customer-segmentation-chart.png)

### Churn prediction
![Churn prediction demo](churn-prediction-demo.png)

## What it does

- Shows customer, active customer and churn counts.
- Displays customer segments created with K-Means.
- Lets you filter and download customer records.
- Takes customer details and shows a churn prediction with Logistic Regression.
- Shows accuracy, ROC-AUC, confusion matrix and classification report on a held-out test split.

## Tools used

Python, Pandas, NumPy, Streamlit, scikit-learn, Matplotlib and Joblib.

## Project files

- `ap.py` – Streamlit dashboard.
- `generate_data.py` – creates the sample customer dataset.
- `eda.py` – basic data checks and charts.
- `segmentation.py` – creates customer groups with K-Means.
- `churn_prediction.py` – trains and evaluates the churn model, then saves it.
- `predict_customer.py` – runs a prediction in the terminal.
- `data/` – customer data and segment data.
- `models/churn_model.pkl` – saved model used by the dashboard.

## Run it locally

1. Clone this repository:

   ```bash
   git clone https://github.com/sudhanshu16-ux/Customer_Intelligence_AI.git
   cd Customer_Intelligence_AI
   ```

2. Install the packages:

   ```bash
   pip install -r requirements.txt
   ```

3. Start the dashboard:

   ```bash
   streamlit run ap.py
   ```

The saved model is included in the repository. If you regenerate the customer data, run `python churn_prediction.py` to train and save a matching model before starting the app.

## Dataset note

The customer records and churn labels are generated for practice. Model scores on this data do not show how well the model would work with real customer data.
