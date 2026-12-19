# Telco Customer Churn Prediction

Predicting which telecom customers are likely to cancel their subscription, using scikit-learn.

## Dataset
IBM Telco Customer Churn (7,043 customers, 21 columns). About 27% of customers churned, so the classes are imbalanced.

## Approach
1. Dropped columns with no signal for churn (customerID, gender, PhoneService, MultipleLines)
2. Converted TotalCharges to numeric (the 11 blank values are customers with tenure = 0, filled with 0)
3. One-Hot Encoding for categorical features
4. Stratified train/test split (80/20)
5. MinMaxScaler fitted on the training set only
6. SMOTE applied to the training set only, to handle class imbalance
7. Compared 6 models, each with and without SMOTE: Logistic Regression, SVC, Random Forest, KNN, AdaBoost, Gradient Boosting

## Results (Logistic Regression + SMOTE, test set)
| Metric (Churn = Yes) | Score |
|---|---|
| Recall | 0.77 |
| Precision | 0.50 |
| F1-score | 0.61 |
| ROC-AUC | 0.832 |

Without SMOTE the same model caught only 53% of churning customers (Recall 0.53). SMOTE trades some precision and accuracy for catching many more customers who are about to leave.

## Key insights
- Month-to-month contracts churn at 43%, versus 2.8% for two-year contracts
- Customers in their first month churn at 62%
- Electronic check users churn at 45%, versus about 15-19% for other payment methods
- Fiber optic customers churn at 42%, versus 19% for DSL

## Why Logistic Regression?
It reached the same F1 as Gradient Boosting (about 0.62), while being simpler and easier to interpret.

## Files
- Telco_Customer_Churn.ipynb: full analysis and modeling
- churn_model.joblib, scaler.joblib, columns.json: saved model, scaler, and feature columns

## Tools
Python, pandas, scikit-learn, imbalanced-learn, matplotlib, seaborn
