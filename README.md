# 💳 Credit Card Fraud Detection

### Machine Learning | Random Forest | Python | Streamlit

An interactive Machine Learning application that analyzes credit card transactions and identifies potentially fraudulent activity using a trained Random Forest classifier.

<p align="center">

**🚀 Live Demo:** [Launch Fraud Detection Dashboard](https://sales-data-analysis-9zu4elfnt39uecavfeeoma.streamlit.app/)

</p>

---

## 📌 Project Overview

Credit card fraud is a major challenge in digital financial transactions. This project uses Machine Learning to analyze transaction patterns and classify transactions as genuine or potentially fraudulent.

The application provides an interactive dashboard where users can upload transaction data, generate predictions, explore fraud probabilities, and evaluate model performance.

## ✨ Features

- Interactive Streamlit dashboard
- CSV transaction data upload
- Machine Learning fraud prediction
- Fraud probability analysis
- Potential fraud and genuine transaction classification
- Transaction distribution visualization
- Fraud probability charts
- Filterable prediction results
- Downloadable prediction reports
- Model performance evaluation
- Confusion matrix visualization

## 🧠 Machine Learning Model

**Algorithm:** Random Forest Classifier  
**Task:** Binary Classification  
**Application Framework:** Streamlit

The model is trained to distinguish between genuine and potentially fraudulent credit card transactions using transaction features.

## 📊 Dataset Overview

| Dataset Property | Value |
|---|---:|
| Total Transactions | 284,807 |
| Genuine Transactions | 284,315 |
| Fraudulent Transactions | 492 |
| Total Features | 31 |
| Input Features | 30 |
| Target Variable | Class |

The dataset contains anonymized transaction features, including V1–V28, Time, and Amount.

## 📈 Model Performance

Evaluated using a separate 25% test dataset.

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 99.87% |
| Precision | 57.93% |
| Recall | 80.51% |
| F1 Score | 67.14% |

### Confusion Matrix

| | Predicted Genuine | Predicted Fraud |
|---|---:|---:|
| Actual Genuine | 70,745 | 69 |
| Actual Fraud | 23 | 95 |

The model detected 95 of the 118 fraud cases in the test set.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn
- Random Forest
- Streamlit
- Matplotlib
- Joblib

## ⚙️ Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/SayyadRuhiya/Credit-Card-Fraud-Detection.git
```

### 2. Navigate to the project folder

```bash
cd Credit-Card-Fraud-Detection
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
python -m streamlit run app.py
```

## 📁 Project Structure

```text
Credit-Card-Fraud-Detection/
│
├── app.py
├── README.md
├── requirements.txt
└── fraud_detection_random_forest_pipeline.joblib
```

## ⚠️ Disclaimer

This project is developed for educational and demonstration purposes.

Predictions indicate potentially fraudulent transactions and do not confirm actual fraudulent activity. The application is not intended to replace professional financial security systems.

## 👩‍💻 Author

**Sayyad Ruhiya**

Machine Learning Project | Credit Card Fraud Detection

