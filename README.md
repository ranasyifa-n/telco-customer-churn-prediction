# Telco Customer Churn Prediction

A supervised machine learning project comparing Decision Tree and Random Forest classifiers to identify customers who are likely to discontinue their telecommunications services.

## Project Overview

Customer retention is an important business objective in the telecommunications industry. Acquiring new customers can be more expensive than retaining existing ones. This project explores how machine learning can help identify customers at risk of churn and support targeted retention strategies.

The analysis uses the **Telco Customer Churn dataset** (7,043 customer records) sourced from Kaggle.

## Objectives

- Explore customer characteristics and patterns associated with churn.
- Build and compare Decision Tree and Random Forest classification models.
- Evaluate model performance using multiple classification metrics.
- Examine the business implications of different model-selection priorities.

## Tools & Technologies

- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- Imbalanced-learn (SMOTE)
- Google Colab

## Methodology

1. **Exploratory Data Analysis:** Investigated churn patterns across contract types, internet services, payment methods, tenure and monthly charges.
2. **Data Preprocessing:** Handled missing values, encoded categorical features, applied a square-root transformation to `TotalCharges`, and standardized numerical features.
3. **Class Imbalance Handling:** Applied SMOTE to the training data.
4. **Model Development:** Trained a Decision Tree (`max_depth=6`) and Random Forest (`n_estimators=200`).
5. **Model Evaluation:** Compared accuracy, precision, recall, F1-score and ROC-AUC using a separate test set.
6. **Business Impact Simulation:** Estimated the potential financial implications of targeting customers identified as likely churners.

## Test Set Results

| Metric | Decision Tree | Random Forest |
|---|---:|---:|
| Accuracy | 0.7417 | 0.7771 |
| Precision | 0.5091 | 0.5728 |
| Recall | **0.7513** | 0.6310 |
| F1-score | **0.6069** | 0.6005 |
| ROC-AUC | 0.8247 | 0.8254 |

## Key Findings

- Month-to-month customers showed substantially higher churn rates than customers on longer-term contracts.
- Customers with shorter tenure and higher monthly charges tended to exhibit greater churn risk.
- Random Forest achieved higher test accuracy and precision.
- Decision Tree achieved higher test recall, identifying 281 of the 374 actual churners, compared with 236 identified by Random Forest.

## Model Selection & Business Implications

The Decision Tree was selected for the illustrative retention scenario because identifying more potential churners was prioritized over minimizing false positives.

Under the simulation assumptions of a $15 retention cost per flagged customer, a 30% retention success rate, and average churner monthly charges of $64.09, the estimated first-year net benefit was:

- Decision Tree: **$56,552**
- Random Forest: **$48,270**

These figures are illustrative estimates, not measured business outcomes. Actual financial impact would depend on real retention costs, customer lifetime value and campaign effectiveness.

## Limitations & Future Improvements

- SMOTE was applied before cross-validation rather than within each training fold. This can introduce data leakage and make cross-validation results overly optimistic. A better approach would use an imbalanced-learn pipeline with SMOTE applied separately within each fold.
- The similar test ROC-AUC scores suggest that the recall difference may partly reflect the classification threshold. Future work could include threshold tuning and comparison with class-weighted models.
- The business simulation relies on assumptions that require validation using real operational data.
- Further evaluation could include precision-recall curves, calibration and cost-sensitive model selection.

## Repository Contents

- `telco_churn_analysis.ipynb` — Exploratory analysis, preprocessing, model training, evaluation and business simulation.

## Dataset

The project uses the Telco Customer Churn dataset from Kaggle. Please refer to the original dataset source and its licensing terms before redistributing the data.

---

*This project was completed as part of the Dibimbing Data Science & Machine Learning program.*