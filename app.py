
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Fraud Detection | ML Dashboard",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# COMPLETE DARK NAVY + TEAL THEME
# =====================================================

st.markdown("""
<style>

:root {
    color-scheme: dark;
}

.stApp {
    background-color: #0b1120 !important;
    color: #e5e7eb !important;
}

[data-testid="stHeader"] {
    background: #0b1120 !important;
}

[data-testid="stToolbar"] {
    background: transparent !important;
}

[data-testid="stSidebar"] {
    background-color: #111827 !important;
    border-right: 1px solid #263247;
}

[data-testid="stSidebar"] * {
    color: #e5e7eb !important;
}

h1, h2, h3, h4 {
    color: #f8fafc !important;
}

p, li, label {
    color: #cbd5e1 !important;
}

/* Metrics */

[data-testid="stMetric"] {
    background: linear-gradient(135deg, #172338, #111827) !important;
    border: 1px solid #263b55 !important;
    padding: 20px !important;
    border-radius: 15px !important;
}

[data-testid="stMetricLabel"] {
    color: #94a3b8 !important;
}

[data-testid="stMetricValue"] {
    color: #2dd4bf !important;
}

[data-testid="stMetricDelta"] {
    color: #2dd4bf !important;
}

/* Text inputs */

.stTextInput input,
.stNumberInput input,
.stDateInput input,
.stTimeInput input,
textarea {
    background-color: #111827 !important;
    color: #e5e7eb !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
}

/* Select boxes */

[data-baseweb="select"] > div {
    background-color: #111827 !important;
    color: #e5e7eb !important;
    border: 1px solid #334155 !important;
}

[data-baseweb="select"] input {
    color: #e5e7eb !important;
}

[data-baseweb="popover"] {
    background-color: #111827 !important;
}

[data-baseweb="menu"] {
    background-color: #111827 !important;
}

[role="option"] {
    background-color: #111827 !important;
    color: #e5e7eb !important;
}

[role="option"]:hover {
    background-color: #0f766e !important;
}

/* Buttons */

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(90deg, #0d9488, #14b8a6) !important;
    color: white !important;
    border: 1px solid #2dd4bf !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #115e59 !important;
    color: white !important;
}

/* File uploader */

[data-testid="stFileUploader"] {
    background: #111827 !important;
    border: 1px dashed #2dd4bf !important;
    border-radius: 12px !important;
    padding: 15px !important;
}

[data-testid="stFileUploader"] section {
    background: #111827 !important;
}

[data-testid="stFileUploader"] button {
    background: #0d9488 !important;
    color: white !important;
    border: 1px solid #2dd4bf !important;
}

/* Tables */

[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background: #111827 !important;
    border: 1px solid #263b55 !important;
    border-radius: 10px !important;
}

/* Alerts */

[data-testid="stAlert"] {
    background: #172338 !important;
    border: 1px solid #263b55 !important;
    border-radius: 12px !important;
}

/* Sidebar navigation */

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #e5e7eb !important;
}

/* Expanders */

[data-testid="stExpander"] {
    background: #111827 !important;
    border: 1px solid #263b55 !important;
    border-radius: 12px !important;
}

/* Checkboxes */

[data-testid="stCheckbox"] label {
    color: #e5e7eb !important;
}

/* Progress bars */

[data-testid="stProgress"] > div > div {
    background-color: #2dd4bf !important;
}

/* Links */

a {
    color: #2dd4bf !important;
}

/* Dividers */

hr {
    border-color: #263247 !important;
}

/* Code blocks */

.stCodeBlock {
    background: #111827 !important;
}

/* Footer */

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# LOAD MODEL
# =====================================================

MODEL_PATH = Path(__file__).parent / "fraud_detection_random_forest_pipeline.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.markdown("""
<div style="
    background:linear-gradient(135deg,#14243c,#0f766e);
    padding:22px;
    border-radius:15px;
    margin-bottom:20px;
">
    <h2 style="color:white;margin:0;">💳 Fraud Detection</h2>
    <p style="color:#ccfbf1;margin-top:8px;">
        Machine Learning Dashboard
    </p>
</div>
""", unsafe_allow_html=True)

page = st.sidebar.radio(
    "NAVIGATION",
    ["Home", "Fraud Detection", "Model Performance"]
)

st.sidebar.divider()

st.sidebar.markdown("### 🛡️ System Status")

st.sidebar.markdown("""
<div style="
    background:#102b29;
    border:1px solid #0f766e;
    padding:15px;
    border-radius:10px;
">
    <span style="color:#2dd4bf;">● Model Loaded Successfully</span>
    <p style="color:#94a3b8;margin-top:12px;">
        Algorithm: Random Forest<br>
        Application: Streamlit<br>
        Task: Binary Classification
    </p>
</div>
""", unsafe_allow_html=True)

st.sidebar.divider()

st.sidebar.caption("Credit Card Fraud Detection | ML Project")

# =====================================================
# HOME PAGE - VISIBLY REDESIGNED LANDING PAGE
# =====================================================

if page == "Home":

    # Hero banner
    st.markdown("""
    <div style="background:radial-gradient(circle at top right,#0f766e 0%,transparent 38%),linear-gradient(135deg,#101b31,#0b1120 70%);
        padding:42px 38px;border-radius:22px;border:1px solid #29465e;margin-bottom:26px;">
        <div style="display:inline-block;background:#123d3b;border:1px solid #1b8178;padding:7px 13px;border-radius:20px;color:#5eead4;font-size:12px;font-weight:700;letter-spacing:1px;">
            MACHINE LEARNING • CLASSIFICATION
        </div>
        <h1 style="font-size:42px;line-height:1.15;margin:20px 0 12px;color:#f8fafc;">Credit Card<br>Fraud Detection</h1>
        <p style="font-size:18px;color:#cbd5e1;max-width:720px;">An interactive machine learning dashboard that analyzes transaction patterns and highlights transactions predicted as potentially fraudulent.</p>
        <div style="margin-top:22px;color:#5eead4;font-weight:600;">Random Forest Model &nbsp; • &nbsp; Streamlit Dashboard &nbsp; • &nbsp; Binary Classification</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Project at a glance")
    st.markdown("<p style='color:#94a3b8;margin-top:-10px;'>Key facts from the dataset and the model's held-out test evaluation.</p>", unsafe_allow_html=True)
    a,b,c,d = st.columns(4)
    with a:
        st.metric("Transactions in Dataset", "284,807")
    with b:
        st.metric("Fraud Cases in Dataset", "492")
    with c:
        st.metric("Test Recall", "80.51%")
    with d:
        st.metric("Test Accuracy", "99.87%")

    st.markdown("""
    <div style="display:flex;gap:14px;flex-wrap:wrap;margin:24px 0;">
      <div style="flex:1;min-width:220px;background:#111c2e;border:1px solid #263b55;border-radius:16px;padding:22px;">
        <div style="font-size:26px;">🔎</div><h3 style="color:#5eead4;margin:10px 0;">Analyze Transactions</h3>
        <p style="color:#cbd5e1;">Upload a transaction CSV and get model predictions, fraud probability scores, summary charts, and downloadable results.</p>
      </div>
      <div style="flex:1;min-width:220px;background:#111c2e;border:1px solid #263b55;border-radius:16px;padding:22px;">
        <div style="font-size:26px;">📈</div><h3 style="color:#5eead4;margin:10px 0;">Evaluate the Model</h3>
        <p style="color:#cbd5e1;">Review Precision, Recall, F1 Score, Accuracy, the confusion matrix, and the model's test-set results.</p>
      </div>
      <div style="flex:1;min-width:220px;background:#111c2e;border:1px solid #263b55;border-radius:16px;padding:22px;">
        <div style="font-size:26px;">🌲</div><h3 style="color:#5eead4;margin:10px 0;">Random Forest</h3>
        <p style="color:#cbd5e1;">The saved preprocessing and classification pipeline is loaded into the dashboard to make predictions on uploaded data.</p>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### About this project")
    left, right = st.columns([1.25,1])
    with left:
        st.markdown("""
        <div style="background:#111827;border:1px solid #263b55;border-radius:16px;padding:24px;">
        <h3 style="color:#5eead4;">The challenge</h3>
        <p style="color:#cbd5e1;">Fraudulent transactions are uncommon compared with genuine transactions. A useful detection model needs to identify suspicious activity while also being mindful of false alerts.</p>
        <h3 style="color:#5eead4;margin-top:20px;">What this project does</h3>
        <ul style="color:#cbd5e1;line-height:1.8;">
          <li>Uses transaction data to train a machine learning classifier</li>
          <li>Predicts genuine or potentially fraudulent transactions</li>
          <li>Displays probability scores and prediction summaries</li>
          <li>Evaluates the model using test-set metrics</li>
        </ul></div>
        """, unsafe_allow_html=True)
    with right:
        st.markdown("""
        <div style="background:linear-gradient(145deg,#14243c,#102b29);border:1px solid #28515b;border-radius:16px;padding:24px;">
        <p style="color:#5eead4;font-size:12px;font-weight:700;letter-spacing:1px;">TEST SET PERFORMANCE</p>
        <h2 style="font-size:34px;color:#f8fafc;margin:5px 0;">80.51%</h2>
        <p style="color:#cbd5e1;">Fraud Recall</p><div style="height:7px;background:#263b55;border-radius:10px;"><div style="width:80.51%;height:7px;background:#2dd4bf;border-radius:10px;"></div></div>
        <h2 style="font-size:34px;color:#f8fafc;margin:22px 0 5px;">57.93%</h2>
        <p style="color:#cbd5e1;">Fraud Precision</p><div style="height:7px;background:#263b55;border-radius:10px;"><div style="width:57.93%;height:7px;background:#38bdf8;border-radius:10px;"></div></div>
        <p style="color:#94a3b8;font-size:12px;margin-top:20px;">Scores are from the test dataset. Real-world performance may differ.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Explore the dashboard")
    st.markdown("Use the navigation in the sidebar to open **Fraud Detection** for predictions or **Model Performance** for evaluation details.")
    st.markdown("""
    <div style="background:#111827;border:1px solid #263b55;border-left:4px solid #2dd4bf;padding:17px;border-radius:12px;color:#94a3b8;margin-top:20px;">
    🛡️ Educational ML project. Predictions indicate potential fraud and do not confirm actual fraudulent activity.
    </div>
    """, unsafe_allow_html=True)

# =====================================================
# FRAUD DETECTION
# =====================================================

elif page == "Fraud Detection":

    st.title("🔍 Fraud Detection")

    st.markdown("""
    <p style="color:#94a3b8;">
    Upload transaction data to analyze potentially fraudulent activity.
    </p>
    """, unsafe_allow_html=True)

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload Transaction CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            data = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Dataset")

            c1, c2 = st.columns(2)

            c1.metric("Total Transactions", f"{len(data):,}")
            c2.metric("Dataset Features", f"{len(data.columns):,}")

            st.dataframe(
                data.head(),
                use_container_width=True
            )

            required_features = [
                "Time",
                *[f"V{i}" for i in range(1, 29)],
                "Amount"
            ]

            missing_features = [
                col for col in required_features
                if col not in data.columns
            ]

            if missing_features:

                st.error(
                    "Missing required features: "
                    + ", ".join(missing_features)
                )

            else:

                if st.button("🚀 Analyze Transactions", type="primary"):

                    with st.spinner("Analyzing transactions..."):

                        X = data[required_features].copy()

                        # Predict in batches to reduce peak memory use on large CSV files.
                        batch_size = 10000
                        prediction_parts = []
                        probability_parts = []

                        for start in range(0, len(X), batch_size):
                            batch = X.iloc[start:start + batch_size]
                            batch_predictions = model.predict(batch)
                            prediction_parts.append(batch_predictions)

                            if hasattr(model, "predict_proba"):
                                batch_probabilities = model.predict_proba(batch)[:, 1]
                            else:
                                batch_probabilities = np.zeros(len(batch_predictions))

                            probability_parts.append(batch_probabilities)

                        predictions = np.concatenate(prediction_parts)
                        probabilities = np.concatenate(probability_parts)

                        results = data.copy()

                        results["Prediction"] = predictions

                        results["Fraud Probability (%)"] = (
                            probabilities * 100
                        ).round(2)

                        results["Prediction Label"] = results[
                            "Prediction"
                        ].map({
                            0: "Genuine",
                            1: "Potential Fraud"
                        })

                        fraud_count = int((predictions == 1).sum())
                        genuine_count = int((predictions == 0).sum())

                        st.session_state["fraud_results"] = results

                        st.success("Analysis completed successfully!")

                        st.divider()

                        st.subheader("Prediction Summary")

                        c1, c2, c3 = st.columns(3)

                        c1.metric("Total Transactions", f"{len(results):,}")
                        c2.metric("Potential Fraud", f"{fraud_count:,}")
                        c3.metric("Predicted Genuine", f"{genuine_count:,}")

                        st.divider()

                        st.subheader("Transaction Distribution")

                        # Use a simple, clearly labeled horizontal bar chart.
                        fig, ax = plt.subplots(figsize=(8, 3.8))
                        fig.patch.set_facecolor("#0b1120")
                        ax.set_facecolor("#111827")

                        labels = ["Potential Fraud", "Predicted Genuine"]
                        values = [fraud_count, genuine_count]
                        colors = ["#f97316", "#2dd4bf"]

                        bars = ax.barh(labels, values, color=colors, height=0.55)
                        ax.set_xlabel("Number of Transactions", color="#cbd5e1")
                        ax.set_title("Predicted Transaction Classes", color="#f8fafc")
                        ax.tick_params(axis="x", colors="#cbd5e1")
                        ax.tick_params(axis="y", colors="#cbd5e1")
                        ax.spines["bottom"].set_color("#334155")
                        ax.spines["left"].set_color("#334155")
                        ax.spines["top"].set_visible(False)
                        ax.spines["right"].set_visible(False)
                        ax.grid(axis="x", linestyle="--", alpha=0.2, color="white")

                        for bar, value in zip(bars, values):
                            ax.text(value, bar.get_y() + bar.get_height() / 2,
                                    f" {value:,}", va="center", color="#f8fafc",
                                    fontsize=10)

                        st.pyplot(fig, clear_figure=True)
                        plt.close(fig)

                        st.subheader("Fraud Probability")

                        # Plot a manageable sample so the browser stays responsive.
                        probability_series = results["Fraud Probability (%)"]
                        plot_limit = min(1500, len(probability_series))
                        probability_sample = probability_series.iloc[:plot_limit]

                        fig, ax = plt.subplots(figsize=(10, 3.8))
                        fig.patch.set_facecolor("#0b1120")
                        ax.set_facecolor("#111827")
                        ax.plot(
                            np.arange(len(probability_sample)),
                            probability_sample.to_numpy(),
                            color="#38bdf8",
                            linewidth=1.2
                        )
                        ax.set_title(
                            f"Fraud Probability for First {plot_limit:,} Transactions",
                            color="#f8fafc"
                        )
                        ax.set_xlabel("Transaction Row (sample)", color="#cbd5e1")
                        ax.set_ylabel("Fraud Probability (%)", color="#cbd5e1")
                        ax.tick_params(colors="#cbd5e1")
                        ax.spines["bottom"].set_color("#334155")
                        ax.spines["left"].set_color("#334155")
                        ax.spines["top"].set_visible(False)
                        ax.spines["right"].set_visible(False)
                        ax.grid(alpha=0.2, linestyle="--", color="white")
                        st.pyplot(fig, clear_figure=True)
                        plt.close(fig)

        except Exception as e:

            st.error(f"Error processing file: {e}")

    # RESULTS FILTER

    if "fraud_results" in st.session_state:

        results = st.session_state["fraud_results"]

        st.divider()

        st.subheader("Prediction Results")

        filter_option = st.selectbox(
            "Filter Transactions",
            ["All", "Potential Fraud", "Genuine"]
        )

        if filter_option == "Potential Fraud":

            filtered_results = results[results["Prediction"] == 1]

        elif filter_option == "Genuine":

            filtered_results = results[results["Prediction"] == 0]

        else:

            filtered_results = results

        # Avoid rendering hundreds of thousands of rows in the browser.
        preview_limit = 1000
        st.caption(
            f"Showing up to the first {preview_limit:,} rows of this filtered view. "
            "The download below contains all filtered rows."
        )
        st.dataframe(
            filtered_results.head(preview_limit),
            use_container_width=True,
            height=420
        )

        csv_data = filtered_results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "📥 Download Results CSV",
            data=csv_data,
            file_name="fraud_detection_results.csv",
            mime="text/csv"
        )

# =====================================================
# MODEL PERFORMANCE
# =====================================================

elif page == "Model Performance":

    st.title("📊 Model Performance")

    st.markdown("""
    <p style="color:#94a3b8;">
    Random Forest evaluation results on the test dataset.
    </p>
    """, unsafe_allow_html=True)

    st.divider()

    precision = 57.93
    recall = 80.51
    f1_score = 67.14
    accuracy = 99.87

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Precision", f"{precision:.2f}%")
    c2.metric("Recall", f"{recall:.2f}%")
    c3.metric("F1 Score", f"{f1_score:.2f}%")
    c4.metric("Accuracy", f"{accuracy:.2f}%")

    st.divider()

    st.subheader("Model Evaluation Chart")

    metrics = {
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1_score,
        "Accuracy": accuracy
    }

    fig, ax = plt.subplots(figsize=(9, 5))

    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#111827")

    bars = ax.bar(
        metrics.keys(),
        metrics.values(),
        color=["#38bdf8", "#2dd4bf", "#a78bfa", "#34d399"]
    )

    ax.set_ylim(0, 100)
    ax.set_ylabel("Score (%)", color="white")
    ax.set_title("Random Forest Evaluation", color="white", fontsize=15)

    ax.tick_params(colors="white")

    ax.spines["bottom"].set_color("#334155")
    ax.spines["left"].set_color("#334155")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.2,
        color="white"
    )

    for bar in bars:

        height = bar.get_height()

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 1,
            f"{height:.2f}%",
            ha="center",
            color="white",
            fontsize=10
        )

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.subheader("Confusion Matrix Heatmap")

    cm = np.array([
        [70745, 69],
        [23, 95]
    ])

    fig, ax = plt.subplots(figsize=(6, 5))

    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#111827")

    heatmap = ax.imshow(cm, cmap="GnBu")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Genuine", "Fraud"], color="white")
    ax.set_yticklabels(["Genuine", "Fraud"], color="white")

    ax.set_xlabel("Predicted Class", color="white")
    ax.set_ylabel("Actual Class", color="white")

    ax.set_title("Actual vs Predicted Transactions", color="white")

    for i in range(2):

        for j in range(2):

            ax.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                color="black",
                fontsize=15,
                fontweight="bold"
            )

    fig.colorbar(heatmap)

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.subheader("Model Insights")

    c1, c2 = st.columns(2)

    with c1:

        st.success("95 Fraud Cases Correctly Detected")
        st.warning("23 Fraud Cases Missed")

    with c2:

        st.info("69 Genuine Transactions Incorrectly Flagged")
        st.success("70,745 Genuine Transactions Correctly Classified")

    st.divider()

    st.subheader("Understanding the Metrics")

    st.markdown("""
    **Precision — 57.93%**

    Among transactions predicted as fraud, approximately 58%
    were actually fraudulent in the test dataset.

    **Recall — 80.51%**

    The model detected approximately 81% of actual fraud cases
    in the test dataset.

    **F1 Score — 67.14%**

    F1 balances precision and recall into a single score.

    **Accuracy — 99.87%**

    The model correctly classified approximately 99.87% of
    transactions in the test dataset. Since fraud is rare,
    accuracy alone is not sufficient to evaluate performance.
    """)

    st.caption(
        "These are test dataset evaluation results. "
        "Real-world performance may differ."
    )

# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div style="
    text-align:center;
    padding:20px;
    color:#64748b;
    border-top:1px solid #263247;
    margin-top:30px;
">
    Credit Card Fraud Detection | Machine Learning Project
</div>
""", unsafe_allow_html=True)
