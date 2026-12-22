
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    auc,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


# ==========================================
# 1. Page Configuration & UI Theme
# ==========================================

st.set_page_config(
    page_title="Credit Risk Decision Engine",
    page_icon=":material/account_balance:",
    layout="wide",
)

with st.sidebar:
    st.markdown("### Credit risk")
    st.caption("Assessment & decision system")
    st.markdown("Portfolio analytics · Application decisioning")

with st.container(border=True):
    st.caption("CREDIT RISK / DECISION SUPPORT")
    st.title(
        "Credit Risk Assessment & Decision System",
        icon=":material/account_balance:",
    )
    st.caption(
        "Machine learning evaluation for default prediction and "
        "real-time loan decisioning"
    )


# ==========================================
# 2. Data Loading & Feature Engineering
# ==========================================

@st.cache_data
def load_credit_data():

    base_dir = os.path.dirname(os.path.abspath(__file__))

    loans_path = os.path.join(base_dir, "loans.csv")
    customers_path = os.path.join(base_dir, "customers_data.csv")
    risk_path = os.path.join(base_dir, "risk assessment.csv")

    required_files = [
        loans_path,
        customers_path,
        risk_path
    ]

    missing_files = [
        os.path.basename(file)
        for file in required_files
        if not os.path.exists(file)
    ]

    if missing_files:
        raise FileNotFoundError(
            f"Missing CSV files: {', '.join(missing_files)}"
        )

    # Read CSV files
    loans = pd.read_csv(loans_path)
    customers = pd.read_csv(customers_path)
    risk = pd.read_csv(risk_path)

    # Merge datasets
    df = loans.merge(
        customers,
        on="customer_id",
        how="left"
    ).merge(
        risk,
        on="application_id",
        how="left"
    )

    # Feature Harmonization
    df["Income"] = df["monthly_income"]
    df["LoanAmount"] = df["funded_amount"]
    df["DTI"] = df["original_dti"]
    df["CreditScore"] = df["credit_score"]

    df["HasDefault"] = (
        df["previous_default_flag"]
        .fillna(0)
        .astype(int)
    )

    # Calculate Coverage Ratio
    coverage = (
        df["collateral_value"].fillna(0)
        / df["funded_amount"].replace(0, np.nan)
    )

    df["CoverageRatio"] = np.clip(
        coverage.fillna(0),
        0,
        3.0
    )

    # Add Loan Term
    if "term_months" in df.columns:
        df["Term"] = df["term_months"].fillna(36)
    else:
        df["Term"] = 36

    # Target variable
    df["IsDefault"] = df["default_flag"].astype(int)

    return df


# Load dataset and handle errors
try:
    dataset = load_credit_data()

except Exception as e:
    st.error(f"Unable to load the project data: {e}")
    st.info(
        "Make sure the three CSV files are in the same folder as app.py "
        "and that their names are correct."
    )
    st.stop()


# ==========================================
# 3. Model Training & Evaluation Setup
# ==========================================

feature_cols = [
    "Income",
    "LoanAmount",
    "DTI",
    "CreditScore",
    "HasDefault",
    "CoverageRatio",
    "Term",
]

# Select features and target
X = dataset[feature_cols].copy()
y = dataset["IsDefault"].copy()

# Convert features to numeric values
for col in feature_cols:
    X[col] = pd.to_numeric(X[col], errors="coerce")

# Replace infinite values with missing values
X = X.replace([np.inf, -np.inf], np.nan)

# Remove rows with missing target values
valid_target = y.notna()
X = X.loc[valid_target].reset_index(drop=True)
y = y.loc[valid_target].reset_index(drop=True)

# Ensure target is integer
y = y.astype(int)

# Check target classes
if y.nunique() < 2:
    st.error(
        "Model training requires at least two target classes: "
        "Default and Non-Default."
    )
    st.stop()

if y.value_counts().min() < 2:
    st.error(
        "There are not enough records in one of the target classes "
        "to perform stratified train/test splitting."
    )
    st.stop()

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Handle features that are completely empty in training data
empty_features = X_train.columns[
    X_train.isna().all()
].tolist()

if empty_features:
    X_train.loc[:, empty_features] = 0
    X_test.loc[:, empty_features] = 0

# Missing Values Imputation
imputer = SimpleImputer(strategy="median")

X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)

# Standardization
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_imputed)
X_test_scaled = scaler.transform(X_test_imputed)


# ==========================================
# Model 1: Logistic Regression
# ==========================================

lr_model = LogisticRegression(
    class_weight="balanced",
    random_state=42,
    max_iter=1000
)

lr_model.fit(X_train_scaled, y_train)

y_pred_lr = lr_model.predict(X_test_scaled)
y_prob_lr = lr_model.predict_proba(X_test_scaled)[:, 1]


# ==========================================
# Model 2: Random Forest
# ==========================================

rf_model = RandomForestClassifier(
    n_estimators=150,
    max_depth=6,
    min_samples_leaf=4,
    class_weight="balanced",
    random_state=42
)

rf_model.fit(X_train_scaled, y_train)

y_pred_rf = rf_model.predict(X_test_scaled)
y_prob_rf = rf_model.predict_proba(X_test_scaled)[:, 1]


# ==========================================
# 4. Streamlit Application Tabs
# ==========================================

tab_eval, tab_predict = st.tabs(
    [
        "📊 Model Evaluation",
        "🎯 Real-Time Loan Assessment"
    ]
)


# ==========================================
# TAB 1: Model Evaluation
# ==========================================

with tab_eval:

    st.subheader("Model Performance Comparison")

    comparison_data = {
        "Metric": [
            "Accuracy",
            "ROC-AUC",
            "Recall",
            "Precision",
            "F1-Score"
        ],

        "Logistic Regression": [
            f"{accuracy_score(y_test, y_pred_lr):.2%}",
            f"{auc(*roc_curve(y_test, y_prob_lr)[:2]):.2%}",
            f"{recall_score(y_test, y_pred_lr, zero_division=0):.2%}",
            f"{precision_score(y_test, y_pred_lr, zero_division=0):.2%}",
            f"{f1_score(y_test, y_pred_lr, zero_division=0):.2%}",
        ],

        "Random Forest": [
            f"{accuracy_score(y_test, y_pred_rf):.2%}",
            f"{auc(*roc_curve(y_test, y_prob_rf)[:2]):.2%}",
            f"{recall_score(y_test, y_pred_rf, zero_division=0):.2%}",
            f"{precision_score(y_test, y_pred_rf, zero_division=0):.2%}",
            f"{f1_score(y_test, y_pred_rf, zero_division=0):.2%}",
        ],
    }

    with st.grid("auto", min_column_width=520, gap="medium"):
        with st.container(border=True):
            st.markdown("**Performance Summary Table**")

            st.dataframe(
                pd.DataFrame(comparison_data),
                hide_index=True,
                alt="Accuracy, ROC-AUC, recall, precision, and F1-score for both models",
            )

        with st.container(border=True):
            st.markdown("**ROC Curve Comparison**")

            fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
            fig.patch.set_facecolor("#FFFFFF")
            ax.set_facecolor("#FFFFFF")

            fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
            fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)

            ax.plot(
                fpr_lr,
                tpr_lr,
                label=f"Logistic Regression (AUC = {auc(fpr_lr, tpr_lr):.2f})",
                color="#10283F",
                linewidth=2.4,
            )

            ax.plot(
                fpr_rf,
                tpr_rf,
                label=f"Random Forest (AUC = {auc(fpr_rf, tpr_rf):.2f})",
                color="#347C76",
                linewidth=2.4,
            )

            ax.plot(
                [0, 1],
                [0, 1],
                linestyle="--",
                color="#9AA9AE",
                linewidth=1.2,
            )

            ax.set_xlabel("False Positive Rate", color="#43545B")
            ax.set_ylabel("True Positive Rate", color="#43545B")
            ax.tick_params(colors="#53656C")
            ax.grid(color="#E7ECEE", linewidth=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#D5DEE1")
            ax.legend(loc="lower right", frameon=False)

            st.pyplot(
                fig,
                alt="ROC comparison of Logistic Regression and Random Forest against the chance baseline",
            )

    st.info(
        "Both models are trained on standardized feature sets. Random Forest "
        "captures non-linear risk interaction while Logistic Regression "
        "provides linear interpretability.",
        title="Analytical insight",
        icon=":material/insights:",
    )


# ==========================================
# TAB 2: Real-Time Loan Assessment
# ==========================================

with tab_predict:

    st.subheader("New Loan Application Assessment")

    c1, c2, c3 = st.columns(3)

    # Customer Profile
    with c1:

        with st.container(border=True):
            st.markdown("**Customer Profile**")

            monthly_income = st.number_input(
                "Monthly Income ($)",
                min_value=1000,
                value=25000,
                step=1000
            )

            credit_score = st.slider(
                "Credit Score (I-Score)",
                min_value=300,
                max_value=850,
                value=740
            )

            prior_default = st.selectbox(
                "Prior Default / Restructuring?",
                ["No", "Yes"],
                index=0
            )

    # Loan Request Details
    with c2:

        with st.container(border=True):
            st.markdown("**Loan Request Details**")

            loan_amount = st.number_input(
                "Requested Amount ($)",
                min_value=1000,
                value=100000,
                step=5000
            )

            loan_term = st.selectbox(
                "Term Length (Months)",
                [12, 24, 36, 48, 60],
                index=2
            )

            monthly_obligations = st.number_input(
                "Existing Monthly Obligations ($)",
                min_value=0,
                value=3000
            )

    # Collateral & Model Selection
    with c3:

        with st.container(border=True):
            st.markdown("**Collateral & Model Selection**")

            collateral_val = st.number_input(
                "Collateral Value ($)",
                min_value=0,
                value=150000,
                step=10000
            )

            selected_model = st.radio(
                "Scoring Engine:",
                [
                    "Random Forest Engine",
                    "Logistic Regression Engine"
                ]
            )

    # Risk Metrics Calculations
    annual_interest_rate = 0.18
    monthly_rate = annual_interest_rate / 12

    monthly_installment = (
        loan_amount
        * monthly_rate
        * (1 + monthly_rate) ** loan_term
    ) / (
        ((1 + monthly_rate) ** loan_term) - 1
    )

    # Calculate DTI
    calculated_dti = (
        monthly_installment + monthly_obligations
    ) / monthly_income

    coverage_ratio = min(
        collateral_val / loan_amount,
        3.0
    )

    has_default_flag = (
        1 if prior_default == "Yes" else 0
    )

    st.space("small")

    if st.button("Evaluate Application", type="primary", width="stretch"):

        input_data = pd.DataFrame(
            [
                {
                    "Income": monthly_income,
                    "LoanAmount": loan_amount,
                    "DTI": calculated_dti,
                    "CreditScore": credit_score,
                    "HasDefault": has_default_flag,
                    "CoverageRatio": coverage_ratio,
                    "Term": loan_term,
                }
            ]
        )

        # Ensure correct feature order
        input_data = input_data[feature_cols]

        # Apply the same preprocessing used during training
        input_imputed = imputer.transform(input_data)
        input_scaled = scaler.transform(input_imputed)

        # Select model
        if "Logistic" in selected_model:

            pd_probability = (
                lr_model.predict_proba(input_scaled)[0][1]
            )

        else:

            pd_probability = (
                rf_model.predict_proba(input_scaled)[0][1]
            )

        pd_percentage = pd_probability * 100
        dti_percentage = calculated_dti * 100

        coverage_percentage = (
            collateral_val / loan_amount
        ) * 100

        # Display metrics
        m1, m2, m3, m4 = st.columns(4)

        m1.metric(
            "Probability of Default (PD)",
            f"{pd_percentage:.2f}%",
            border=True,
        )

        m2.metric(
            "Debt-to-Income (DTI)",
            f"{dti_percentage:.1f}%",
            border=True,
        )

        m3.metric(
            "Collateral Coverage",
            f"{coverage_percentage:.1f}%",
            border=True,
        )

        # Risk Tier
        if pd_percentage < 35:

            risk_tier = "Low Risk"

        elif pd_percentage < 55:

            risk_tier = "Medium Risk"

        else:

            risk_tier = "High Risk"

        m4.metric(
            "Risk Rating",
            risk_tier,
            border=True,
        )

        st.write("")

        # Decision Policy Logic
        if (
            pd_percentage <= 35
            and dti_percentage <= 50
            and has_default_flag == 0
        ):

            st.success(
                "The applicant demonstrates "
                "low default risk, acceptable debt ratio, "
                "and clean credit history.",
                title="Approved",
            )

        elif (
            pd_percentage <= 55
            and dti_percentage <= 60
        ):

            st.warning(
                "Requires additional guarantor or income verification "
                "before underwriting.",
                title="Conditional Approval",
            )

        else:

            st.error(
                "High default probability or excessive debt-to-income "
                "ratio beyond policy limits.",
                title="Declined",
            )
