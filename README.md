# Marketing Campaign Response Prediction

### Predicting Customer Response to Marketing Campaigns using Customer Personality Analysis

---

## Project Overview

This project builds an end-to-end machine learning pipeline to predict whether a customer will
respond positively (`Response = 1`) to a company's marketing campaign, based on demographic
attributes, purchasing behavior, and past campaign engagement.

The pipeline covers the full data science workflow, from raw data to a tuned, evaluated
classification model, and closes with actionable business recommendations.

---

## Workflow

1. Data Loading & Inspection
2. Data Cleaning & Missing Value Treatment
3. Exploratory Data Analysis (EDA)
4. Feature Engineering
5. Outlier Detection & Removal
6. Encoding & Feature Scaling
7. Class Imbalance Handling (SMOTE)
8. Model Building (Logistic Regression, Random Forest, Gradient Boosting, XGBoost, LightGBM)
9. Hyperparameter Tuning
10. Model Evaluation & Comparison
11. Feature Importance Analysis
12. Conclusions & Business Recommendations

---

## Dataset Description

| Feature | Description |
|---|---|
| `ID` | Customer's unique identifier |
| `Year_Birth` | Customer's birth year |
| `Education` | Customer's education level |
| `Marital_Status` | Customer's marital status |
| `Income` | Customer's yearly household income |
| `Kidhome` / `Teenhome` | Number of children / teenagers in household |
| `Dt_Customer` | Date of customer's enrollment with the company |
| `Recency` | Number of days since last purchase |
| `MntWines`, `MntFruits`, `MntMeatProducts`, `MntFishProducts`, `MntSweetProducts`, `MntGoldProds` | Amount spent on each product category in the last 2 years |
| `NumDealsPurchases` | Number of purchases made with a discount |
| `NumWebPurchases`, `NumCatalogPurchases`, `NumStorePurchases` | Number of purchases by channel |
| `NumWebVisitsMonth` | Number of visits to the company's website in the last month |
| `AcceptedCmp1`–`AcceptedCmp5` | Whether the customer accepted the offer in campaigns 1–5 |
| `Complain` | Whether the customer complained in the last 2 years |
| `Response` (**Target**) | Whether the customer accepted the offer in the last campaign |

> Place the raw dataset file as `marketing_campaign.csv` (tab-separated) in the project root before
> running the notebook.

---

## Feature Engineering

The following derived features are engineered to improve model performance:

- **Age** — computed from birth year
- **Customer_Tenure_Days** — days since customer enrollment
- **Total_Spending** — sum of spending across all product categories
- **Total_Purchases** — sum of purchases across all channels
- **Total_Children** — kids and teenagers combined
- **Family_Size** — household size estimated from marital status and children
- **Total_Accepted_Campaigns** — number of previous campaigns accepted
- **Avg_Spending_Per_Purchase** — average transaction value

---

## Project Structure

```
├── Marketing_Campaign_Prediction.ipynb   # Main analysis and modeling notebook
├── marketing_campaign.csv                # Raw dataset (not included, must be added locally)
└── README.md                             # Project documentation
```

---

## Tech Stack

- **Python 3.10+**
- **Data Handling:** pandas, numpy
- **Visualization:** matplotlib, seaborn
- **Machine Learning:** scikit-learn, XGBoost, LightGBM
- **Imbalanced Data:** imbalanced-learn (SMOTE)

---

## Installation

```bash
git clone <repository-url>
cd marketing-campaign-prediction
pip install -r requirements.txt
```

### requirements.txt

```
numpy
pandas
matplotlib
seaborn
scikit-learn
imbalanced-learn
xgboost
lightgbm
jupyter
```

---

## Usage

1. Add the dataset file `marketing_campaign.csv` to the project root.
2. Launch Jupyter Notebook:

```bash
jupyter notebook Marketing_Campaign_Prediction.ipynb
```

3. Run all cells sequentially to reproduce the full pipeline, from data cleaning to final model
   evaluation.

---

## Models Evaluated

| Model | Description |
|---|---|
| Logistic Regression | Baseline linear classifier |
| Random Forest | Ensemble of decision trees |
| Gradient Boosting | Sequential boosted trees |
| XGBoost | Optimized gradient boosting framework |
| LightGBM | Fast, histogram-based gradient boosting |

Models are compared using **Accuracy, Precision, Recall, F1-Score, and ROC-AUC**. The
best-performing model is further optimized using `GridSearchCV` with stratified cross-validation.

---

## Results Summary

- The tuned **XGBoost** model achieved the strongest overall performance after hyperparameter
  optimization and SMOTE-based class balancing.
- **Total spending, income, and prior campaign acceptance** emerged as the most influential
  predictors of a positive campaign response.
- Customers who are **recently active and higher-spending** show the highest likelihood of
  responding to new campaigns.

---

## Business Recommendations

1. **Target high-value, recently active customers** first — they show the highest conversion probability.
2. **Segment campaigns by education and family structure**, since spending patterns vary meaningfully
   across these groups.
3. **Use the trained model as a lead-scoring system** to prioritize outreach and reduce campaign costs
   while maintaining response volume.
4. Periodically **retrain the model** as new campaign data becomes available to prevent concept drift.

---

## License

This project is released under the MIT License.

## Author

Maintained as part of a customer analytics and marketing prediction portfolio project.
