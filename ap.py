from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score
)

# ---------------------------------
# Page Configuration
# ---------------------------------

st.set_page_config(
    page_title="Customer Intelligence AI",
    page_icon="📊",
    layout="wide"
)

# ---------------------------------
# Sidebar Navigation
# ---------------------------------

st.sidebar.title("Customer Intelligence AI")
st.sidebar.caption("Customer Analytics Dashboard")

page = st.sidebar.radio(
    "Navigate to",
    [
        "Dashboard",
        "Customer Analysis",
        "Churn Prediction",
        "Model Performance"
    ]
)

# ---------------------------------
# Main Title
# ---------------------------------

st.title("Customer Intelligence AI")

st.caption("Customer Analytics & Machine Learning Dashboard")

st.markdown(
    """
    This dashboard helps businesses understand
    customer behaviour, identify customer segments,
    and predict possible customer churn.
    """
)

# ---------------------------------
# Load Dataset and Model
# ---------------------------------

@st.cache_data
def load_datasets():
    return (
        pd.read_csv("data/customers.csv"),
        pd.read_csv("data/customer_segments.csv")
    )


df, segments_df = load_datasets()

features = [
    "Age",
    "AnnualIncome",
    "SpendingScore",
    "PurchaseFrequency",
    "TotalSpend",
    "LastPurchaseDaysAgo"
]


MODEL_PATH = Path(__file__).resolve().parent / "models" / "churn_model.pkl"


@st.cache_resource
def load_prediction_model():
    return joblib.load(MODEL_PATH)


model = load_prediction_model()


# ---------------------------------
# Model Evaluation Calculations
# ---------------------------------

@st.cache_data
def calculate_model_evaluation(data):
    X = data[features]
    y = data["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Keep evaluation on a held-out split using a separate model.
    evaluation_model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ])
    evaluation_model.fit(X_train, y_train)
    y_pred = evaluation_model.predict(X_test)

    accuracy_value = accuracy_score(y_test, y_pred) * 100
    y_probability_value = evaluation_model.predict_proba(X_test)[:, 1]
    auc_value = roc_auc_score(y_test, y_probability_value)

    return (
        X_test, y_test, y_pred, accuracy_value,
        y_probability_value, auc_value
    )


(
    X_test, y_test, y_pred, accuracy,
    y_probability, auc_score
) = calculate_model_evaluation(df)

# ---------------------------------
# PAGE 1: DASHBOARD
# ---------------------------------

if page == "Dashboard":

    st.header("Customer Overview")

    total_customers = len(df)

    churned_customers = int(df["Churn"].sum())

    active_customers = total_customers - churned_customers

    churn_rate = (churned_customers / total_customers) * 100

    st.subheader("Key Customer Metrics")

    # Circular KPI progress charts
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.5))
    kpi_items = [
        (axes[0], "Total Customers", total_customers, 500, "#3498DB", f"{total_customers}"),
        (axes[1], "Churned Customers", churned_customers, 500, "#E67E22", f"{churned_customers}"),
        (axes[2], "Active Customers", active_customers, 500, "#27AE60", f"{active_customers}"),
        (axes[3], "Churn Rate", churn_rate, 100, "#8E44AD", f"{churn_rate:.0f}%")
    ]

    for ax, title, value, max_value, color, label in kpi_items:
        progress = max(0, min(float(value) / float(max_value), 1))
        ax.pie(
            [progress, 1 - progress],
            startangle=90,
            counterclock=False,
            colors=[color, "#EAECEF"],
            wedgeprops={"width": 0.22, "edgecolor": "white", "linewidth": 2}
        )
        ax.text(0, 0.06, label, ha="center", va="center",
                fontsize=18, fontweight="bold", color="#262730")
        ax.text(0, -0.20, f"{progress * 100:.0f}%", ha="center", va="center",
                fontsize=9, color="#666666")
        ax.set_title(title, fontsize=10, fontweight="bold", pad=8)
        ax.set_aspect("equal")

    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.divider()

    st.subheader("Customer Churn Distribution")

    churn_counts = df["Churn"].value_counts()
    active_count = int(churn_counts.get(0, 0))
    churned_count = int(churn_counts.get(1, 0))

    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(
        ["Active Customers", "Churned Customers"],
        [active_count, churned_count],
        color=["#2E86C1", "#E67E22"],
        width=0.55
    )

    ax.set_ylabel("Number of Customers")
    ax.set_title("Active vs Churned Customers")
    ax.set_ylim(0, max(active_count, churned_count) * 1.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.bar_label(bars, padding=4, fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

# ---------------------------------
# PAGE 2: CUSTOMER ANALYSIS
# ---------------------------------

elif page == "Customer Analysis":

    st.header("Customer Segmentation")

    segment_counts = (
        segments_df["Segment"]
        .value_counts()
        .sort_index()
    )

    segment_chart = pd.DataFrame({
        "Segment": [
            f"Segment {i}" for i in segment_counts.index
        ],
        "Number of Customers": segment_counts.values
    })

    st.subheader("Customers in Each Segment")

    st.bar_chart(
        segment_chart,
        x="Segment",
        y="Number of Customers"
    )

    st.divider()

    st.subheader("Customer Segment Analysis")

    segment_summary = segments_df.groupby("Segment").agg(
        Total_Customers=("CustomerID", "count"),
        Average_Income=("AnnualIncome", "mean"),
        Average_Spending=("SpendingScore", "mean"),
        Average_Purchases=("PurchaseFrequency", "mean"),
        Average_Total_Spend=("TotalSpend", "mean")
    ).round(2)

    st.dataframe(
        segment_summary,
        use_container_width=True
    )

    st.divider()

    st.subheader("Income vs Spending Analysis")

    st.scatter_chart(
        segments_df,
        x="AnnualIncome",
        y="SpendingScore",
        color="Segment"
    )

    st.divider()

    st.subheader("Customer Database")

    search_id = st.text_input("Search Customer ID")

    if search_id:

        filtered_df = df[
            df["CustomerID"].astype(str).str.contains(
                search_id,
                case=False,
                regex=False
            )
        ]

    else:

        filtered_df = df

    st.dataframe(
        filtered_df,
        use_container_width=True
    )

    st.caption(
        f"Showing {len(filtered_df)} customer records."
    )

    st.download_button(
        label="Download Customer Data",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="customer_data.csv",
        mime="text/csv",
        key="download_customer_data"
    )

    st.divider()

    st.subheader("Explore Customer Segments")

    selected_segment = st.selectbox(
        "Select Customer Segment",
        sorted(segments_df["Segment"].unique())
    )

    selected_customers = segments_df[
        segments_df["Segment"] == selected_segment
    ]

    st.write(
        f"Total customers in Segment {selected_segment}: "
        f"{len(selected_customers)}"
    )

    st.dataframe(
        selected_customers,
        use_container_width=True
    )

    st.divider()

    st.subheader("Churn Rate by Customer Segment")

    segment_churn = (
        segments_df.groupby("Segment")["Churn"]
        .mean()
        .mul(100)
        .round(2)
        .reset_index()
    )

    segment_churn.columns = [
        "Segment",
        "Churn Rate (%)"
    ]

    st.bar_chart(
        segment_churn,
        x="Segment",
        y="Churn Rate (%)"
    )

    st.dataframe(
        segment_churn,
        use_container_width=True
    )

    st.divider()

    st.subheader("Business Insights")

    high_spending_segment = segment_summary[
        "Average_Spending"
    ].idxmax()

    high_churn_segment = segment_churn.loc[
        segment_churn["Churn Rate (%)"].idxmax(),
        "Segment"
    ]

    st.info(
        f"Segment {high_spending_segment} "
        "has the highest average spending score."
    )

    st.warning(
        f"Segment {high_churn_segment} "
        "has the highest customer churn rate."
    )

    st.success(
        "Businesses can use these findings "
        "to improve customer retention strategies."
    )

# ---------------------------------
# PAGE 3: CHURN PREDICTION
# ---------------------------------

elif page == "Churn Prediction":

    st.header("Predict Customer Churn")

    st.write("Enter customer details to predict churn.")
    st.caption(
        "This model uses sample data created for practice. Do not use it "
        "to make decisions about real customers."
    )

    with st.form("churn_prediction_form"):
        age = st.number_input(
            "Age",
            min_value=int(df["Age"].min()),
            max_value=int(df["Age"].max()),
            value=25
        )
    
        income = st.number_input(
            "Annual Income",
            min_value=int(df["AnnualIncome"].min()),
            max_value=int(df["AnnualIncome"].max()),
            value=50000
        )
    
        spending_score = st.slider(
            "Spending Score",
            min_value=int(df["SpendingScore"].min()),
            max_value=int(df["SpendingScore"].max()),
            value=50
        )
    
        purchase_frequency = st.number_input(
            "Purchase Frequency",
            min_value=int(df["PurchaseFrequency"].min()),
            max_value=int(df["PurchaseFrequency"].max()),
            value=5
        )
    
        total_spend = st.number_input(
            "Total Spend",
            min_value=int(df["TotalSpend"].min()),
            max_value=int(df["TotalSpend"].max()),
            value=10000
        )
    
        last_purchase = st.number_input(
            "Days Since Last Purchase",
            min_value=int(df["LastPurchaseDaysAgo"].min()),
            max_value=int(df["LastPurchaseDaysAgo"].max()),
            value=30
        )
    
        predict_clicked = st.form_submit_button("Predict Churn")

    if predict_clicked:
        customer_data = pd.DataFrame({
            "Age": [age],
            "AnnualIncome": [income],
            "SpendingScore": [spending_score],
            "PurchaseFrequency": [purchase_frequency],
            "TotalSpend": [total_spend],
            "LastPurchaseDaysAgo": [last_purchase]
        })

        prediction = model.predict(customer_data)

        probability = model.predict_proba(
            customer_data
        )[0][1]

        if prediction[0] == 1:

            st.error(
                "This customer is likely to churn."
            )

        else:

            st.success(
                "This customer is likely to stay."
            )

        st.metric(
            "Churn Probability",
            f"{probability * 100:.2f}%"
        )

# ---------------------------------
# PAGE 4: MODEL PERFORMANCE
# ---------------------------------

elif page == "Model Performance":

    st.header("Model Performance & Evaluation")

    st.info(
        "The dataset is generated for practice, so these scores do not "
        "show how the model would perform on real customer data."
    )

    st.subheader("Model Accuracy")

    col1, col2 = st.columns(2)

    col1.metric(
        "Model Accuracy",
        f"{accuracy:.2f}%"
    )

    col2.metric(
        "ROC-AUC Score",
        f"{auc_score:.2f}"
    )

    st.write(
        "Accuracy measures how many predictions "
        "were correct on the test dataset."
    )

    st.divider()

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    confusion_df = pd.DataFrame(
        cm,
        index=["Actual Not Churned", "Actual Churned"],
        columns=[
            "Predicted Not Churned",
            "Predicted Churned"
        ]
    )

    st.dataframe(
        confusion_df,
        use_container_width=True
    )

    st.divider()

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Not Churned", "Churned"],
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    st.subheader("Churn Class Metrics")
    churn_metrics = report["Churned"]
    metric_cols = st.columns(3)
    metric_cols[0].metric("Churn Precision", f"{churn_metrics['precision'] * 100:.1f}%")
    metric_cols[1].metric("Churn Recall", f"{churn_metrics['recall'] * 100:.1f}%")
    metric_cols[2].metric("Churn F1-Score", f"{churn_metrics['f1-score'] * 100:.1f}%")
    st.caption(
        "These scores use the held-out test data. Recall measures how many "
        "churned customers were identified, while precision measures how "
        "many flagged customers were actually churned in this test set."
    )

    st.dataframe(
        report_df.round(2),
        use_container_width=True
    )

    st.divider()

    st.subheader("ROC Curve Analysis")

    fpr, tpr, _ = roc_curve(
        y_test,
        y_probability
    )

    fig, ax = plt.subplots()

    ax.plot(
        fpr,
        tpr,
        label=f"AUC = {auc_score:.2f}"
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()

    st.pyplot(fig)

    plt.close(fig)

    st.divider()

    st.subheader("Download Model Report")

    evaluation_report = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "ROC-AUC",
            "Precision - Churned",
            "Recall - Churned",
            "F1 Score - Churned"
        ],
        "Score": [
            accuracy / 100,
            auc_score,
            report["Churned"]["precision"],
            report["Churned"]["recall"],
            report["Churned"]["f1-score"]
        ]
    })

    st.dataframe(
        evaluation_report.round(3),
        use_container_width=True
    )

    report_csv = evaluation_report.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Model Report",
        data=report_csv,
        file_name="model_evaluation_report.csv",
        mime="text/csv",
        key="download_model_report"
    )