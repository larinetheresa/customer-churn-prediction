# Customer Churn Prediction

An end-to-end machine learning project that predicts whether a telecommunications customer is likely to discontinue their service using customer demographics, account information, subscribed services, and billing details.

**Live Application:** [Customer Churn Prediction – Streamlit](https://customer-churn-prediction-kcc8tsrfhmbdqv9au7oekg.streamlit.app/)

**GitHub Repository:** [Customer Churn Prediction](https://github.com/larinetheresa/customer-churn-prediction)

## Project Overview

Customer churn is a major challenge for telecommunications companies because losing existing customers can result in reduced revenue and increased customer acquisition costs.

This project develops a machine learning classification model to identify customers who are likely to churn. An interactive Streamlit application allows users to enter customer details and obtain churn predictions along with estimated churn probabilities.

## Problem Statement

The objective is to build a classification model that identifies potential customer churners and supports proactive customer retention strategies.

## Dataset

- **Dataset:** IBM Telco Customer Churn
- **Source:** [Kaggle – Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Original records:** 7,043
- **Original independent variables:** 20
- **Target variable:** Churn (Yes/No)

### Dataset Attribution

Attribution: Original dataset authors.

License information: Data files © Original Authors.

The dataset is not redistributed in this repository. Please refer to the original Kaggle page for access and usage terms.

## Technologies Used

- **Programming:** Python
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn, XGBoost
- **Model Persistence:** Joblib
- **Web Application:** Streamlit
- **Development Tools:** Jupyter Notebook, Visual Studio Code

## Project Workflow

1. Data collection and understanding
2. Data cleaning and handling missing values
3. Exploratory Data Analysis (EDA)
4. Feature selection and preprocessing
5. Train-test splitting
6. Model building and comparison
7. Hyperparameter tuning using RandomizedSearchCV
8. Classification threshold optimization
9. Model evaluation
10. Model serialization using Joblib
11. Streamlit application development
12. Deployment using Streamlit Community Cloud

## Exploratory Data Analysis

Key observations from the analysis:

- Month-to-month contract customers showed higher churn.
- Customers with shorter tenure were more likely to churn.
- Customers with higher monthly charges showed higher churn.
- Customers without TechSupport and OnlineSecurity showed higher churn.
- Electronic check users showed higher churn.

These observations represent associations in the dataset, not causal relationships.

## Models Evaluated

The following classification algorithms were implemented and compared:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- Support Vector Machine (SVM)

## Final Model

**Selected Algorithm:** XGBoost Classifier

**Classification Threshold:** 0.30

The classification threshold was selected using cross-validated predictions on the training data to improve the detection of potential churners.

### Final Test Performance

| Metric | Score |
|---|---:|
| Accuracy | 75% |
| Precision (Churn = Yes) | 52% |
| Recall (Churn = Yes) | 77% |
| F1-score (Churn = Yes) | 62% |
| ROC-AUC | 84.56% |

The selected model prioritizes identifying potential churners. Its higher recall helps detect more customers who may leave, while accepting some false-positive predictions.

## Streamlit Application

The deployed application provides an interactive interface that allows users to:

- Enter customer demographic information.
- Enter account and billing details.
- Select subscribed services.
- Generate customer churn predictions.
- View estimated churn probability.
- View the classification threshold and churn risk category.
- Receive general customer retention suggestions.

**Try the application:** [Launch Customer Churn Prediction](https://customer-churn-prediction-kcc8tsrfhmbdqv9au7oekg.streamlit.app/)

## Screenshots

## Screenshots

### Application Home Page
![Customer Churn Prediction Home](screenshots/home.png)

### Prediction Results
![Customer Churn Prediction Results](screenshots/prediction.png)
## Installation and Execution

Clone the repository:

```bash
git clone https://github.com/larinetheresa/customer-churn-prediction.git
cd customer-churn-prediction
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## Future Improvements

- Implement batch predictions through CSV uploads.
- Improve model performance through further experimentation.
- Add model explainability using SHAP.
- Develop customer segmentation strategies.
- Explore model monitoring and performance tracking.

## Author

**Data Science Project – Customer Churn Prediction**