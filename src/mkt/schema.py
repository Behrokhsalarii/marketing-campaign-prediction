"""Canonical raw schema and explicit semantics for the public dataset."""

from __future__ import annotations

from dataclasses import dataclass

RAW_COLUMNS = [
    "ID", "Year_Birth", "Education", "Marital_Status", "Income", "Kidhome", "Teenhome",
    "Dt_Customer", "Recency", "MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts",
    "MntSweetProducts", "MntGoldProds", "NumDealsPurchases", "NumWebPurchases",
    "NumCatalogPurchases", "NumStorePurchases", "NumWebVisitsMonth", "AcceptedCmp3",
    "AcceptedCmp4", "AcceptedCmp5", "AcceptedCmp1", "AcceptedCmp2", "Complain", "Z_CostContact",
    "Z_Revenue", "Response",
]
TARGET = "Response"
FEATURE_COLUMNS = [c for c in RAW_COLUMNS if c not in ("ID", TARGET)]
EDUCATION = ["Graduation", "PhD", "Master", "2n Cycle", "Basic"]
MARITAL = ["Married", "Together", "Single", "Divorced", "Widow", "Alone", "Absurd", "YOLO"]
FLAGS = ["AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5", "Complain"]
COUNTS = ["Kidhome", "Teenhome", "NumDealsPurchases", "NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases", "NumWebVisitsMonth"]
SPENDING = ["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds"]
CATEGORICAL = ["Education", "Marital_Status"]
MODEL_FEATURES = [
    "Education", "Marital_Status", "Income", "Kidhome", "Teenhome", "Recency", "MntWines",
    "MntFruits", "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds",
    "NumDealsPurchases", "NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases",
    "NumWebVisitsMonth", "AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3", "AcceptedCmp4",
    "AcceptedCmp5", "Complain", "Age", "Customer_Tenure_Days", "Income_Missing",
    "Age_Anomaly", "Income_Anomaly",
]
NUMERIC = [c for c in MODEL_FEATURES if c not in CATEGORICAL]

DISPLAY_NAMES = {
    "MntWines": "spend_wines", "MntFruits": "spend_fruits", "MntMeatProducts": "spend_meat_products",
    "MntFishProducts": "spend_fish_products", "MntSweetProducts": "spend_sweet_products", "MntGoldProds": "spend_gold_products",
    "NumDealsPurchases": "deals_purchases", "NumWebPurchases": "web_purchases", "NumCatalogPurchases": "catalog_purchases",
    "NumStorePurchases": "store_purchases", "NumWebVisitsMonth": "web_visits_month", "Kidhome": "children_at_home",
    "Teenhome": "teenagers_at_home", "Complain": "complaint_flag", "Income": "income_log1p", "Recency": "recency_days",
    "Age": "age_years", "Customer_Tenure_Days": "customer_tenure_days", "Income_Missing": "income_missing",
    "Age_Anomaly": "age_anomaly", "Income_Anomaly": "income_anomaly", "Education": "education", "Marital_Status": "marital_status",
    **{f"AcceptedCmp{i}": f"accepted_campaign_{i}" for i in range(1, 6)},
}


def display_feature(name: str) -> str:
    if name in DISPLAY_NAMES:
        return DISPLAY_NAMES[name]
    if name.startswith("Education_"):
        return "education_" + name.split("_", 1)[1].lower()
    if name.startswith("Marital_Status_"):
        return "marital_status_" + name[len("Marital_Status_"):].lower()
    if name.startswith("marital_status_status_"):
        return "marital_status_" + name[len("marital_status_status_"):].lower()
    return name


@dataclass(frozen=True)
class Seeds:
    primary: int = 42
    split: int = 42
    bootstrap: int = 42
    cv: tuple[int, ...] = (42, 43, 44)
    stability: tuple[int, ...] = (42, 43, 44, 45, 46)


SEEDS = Seeds()
