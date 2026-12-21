# Customer Churn Prediction

## Project Overview
A machine learning project that predicts whether a telecommunications customer is likely to discontinue their service. The project uses customer demographics, account information, subscribed services and billing details to identify potential churners.

An interactive web application built using Streamlit allows users to enter customer information and obtain churn predictions.

## Problem Statement
Customer churn affects telecommunications companies through lost revenue and increased customer acquisition costs.

The objective is to develop a classification model that identifies customers who are likely to churn, helping businesses take proactive retention measures.

## Dataset
- **Dataset:** IBM Telco Customer Churn
- **Source:** [Kaggle - Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Original records:** 7,043
- **Original features:** 20 independent variables and one target variable
- **Target:** Churn (Yes/No)
## Dataset and Attribution

Dataset: IBM Telco Customer Churn

Source:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Attribution: Original dataset authors.

License: Data files © Original Authors.
The dataset is not redistributed in this repository.
Please refer to the original Kaggle page for access and usage terms.

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- Streamlit
- Joblib
- Jupyter Notebook
- Visual Studio Code

## Project Workflow
1. Data collection
2. Data cleaning and preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature engineering
5. Train-test splitting
6. Model building and comparison
7. Hyperparameter tuning
8. Classification threshold optimization
9. Model evaluation
10. Streamlit application development

## Models Evaluated
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- Support Vector Machine (SVM)

## Final Model
**Selected algorithm:** XGBoost Classifier

**Selected classification threshold:** 0.30

The threshold was selected using cross-validated predictions on the training data to improve churn detection.

### Final Test Performance

| Metric | Score |
|---|---:|
| Accuracy | 75% |
| Precision (Churn = Yes) | 52% |
| Recall (Churn = Yes) | 77% |
| F1-score (Churn = Yes) | 62% |
| ROC-AUC | 84.56% |

The model prioritizes identifying potential churners while accepting a higher number of false positives.

## Streamlit Application
The application allows users to:
- Enter customer demographic information.
- Enter account and billing details.
- Select subscribed services.
- Generate churn predictions.
- View estimated churn probability.
- Receive general customer retention suggestions.

## Installation and Execution

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd customer-churn-prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Future Improvements
- Add batch predictions through CSV uploads.
- Improve model performance through further experimentation.
- Add explainability using SHAP.
- Develop customer segmentation.
- Deploy the application online.

## Author
Data Science Project | Customer Churn Prediction