"""Verbatim extraction of the audited notebook code cells (baseline 17fae2f)."""

# %% cell 2
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from datetime import datetime

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

from imblearn.over_sampling import SMOTE

import xgboost as xgb
import lightgbm as lgb

import warnings
warnings.filterwarnings("ignore")

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.titleweight"] = "bold"

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# %% cell 4
df = pd.read_csv("marketing_campaign.csv", sep="\t")
print(f"Dataset shape: {df.shape}")
df.head()

# %% cell 5
df.info()

# %% cell 6
df.describe().T

# %% cell 8
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
print(missing)

df = df.dropna(subset=["Income"]).reset_index(drop=True)
print(f"Shape after dropping missing Income: {df.shape}")

# %% cell 9
print(f"Duplicate rows: {df.duplicated().sum()}")
df = df.drop_duplicates().reset_index(drop=True)

# %% cell 10
print(df["Marital_Status"].value_counts())
print()
print(df["Education"].value_counts())

# %% cell 11
df["Marital_Status"] = df["Marital_Status"].replace(
    {"Alone": "Single", "Absurd": "Single", "YOLO": "Single"}
)

# %% cell 13
current_year = datetime.now().year

df["Age"] = current_year - df["Year_Birth"]

df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], format="%d-%m-%Y")
df["Customer_Tenure_Days"] = (df["Dt_Customer"].max() - df["Dt_Customer"]).dt.days

spend_cols = ["MntWines", "MntFruits", "MntMeatProducts",
              "MntFishProducts", "MntSweetProducts", "MntGoldProds"]
df["Total_Spending"] = df[spend_cols].sum(axis=1)

purchase_cols = ["NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases"]
df["Total_Purchases"] = df[purchase_cols].sum(axis=1)

df["Total_Children"] = df["Kidhome"] + df["Teenhome"]

df["Family_Size"] = df["Marital_Status"].map(
    {"Married": 2, "Together": 2, "Single": 1, "Divorced": 1, "Widow": 1}
).fillna(1) + df["Total_Children"]

df["Education"] = df["Education"].replace(
    {"Basic": "Undergraduate", "2n Cycle": "Undergraduate",
     "Graduation": "Graduate", "Master": "Postgraduate", "PhD": "Postgraduate"}
)

campaign_cols = ["AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5"]
df["Total_Accepted_Campaigns"] = df[campaign_cols].sum(axis=1)

df["Avg_Spending_Per_Purchase"] = df["Total_Spending"] / df["Total_Purchases"].replace(0, 1)

df.drop(columns=["ID", "Year_Birth", "Dt_Customer", "Z_CostContact", "Z_Revenue"],
        inplace=True, errors="ignore")

df.head()

# %% cell 15
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.boxplot(x=df["Age"], ax=axes[0], color="#4C72B0")
axes[0].set_title("Age Distribution")
sns.boxplot(x=df["Income"], ax=axes[1], color="#55A868")
axes[1].set_title("Income Distribution")
plt.tight_layout()
plt.show()

# %% cell 16
df = df[(df["Age"] <= 90) & (df["Income"] <= 200000)].reset_index(drop=True)
print(f"Shape after outlier removal: {df.shape}")

# %% cell 18
plt.figure(figsize=(6, 5))
ax = sns.countplot(x="Response", data=df, palette="Set2")
ax.set_title("Target Class Distribution (Response)")
for p in ax.patches:
    ax.annotate(f"{p.get_height()}", (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
plt.show()

print(df["Response"].value_counts(normalize=True) * 100)

# %% cell 19
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(df["Age"], kde=True, ax=axes[0], color="#4C72B0")
axes[0].set_title("Age Distribution")
sns.histplot(df["Income"], kde=True, ax=axes[1], color="#DD8452")
axes[1].set_title("Income Distribution")
plt.tight_layout()
plt.show()

# %% cell 20
plt.figure(figsize=(8, 5))
sns.boxplot(x="Response", y="Total_Spending", data=df, palette="Set3")
plt.title("Total Spending vs Campaign Response")
plt.show()

# %% cell 21
plt.figure(figsize=(8, 5))
sns.boxplot(x="Response", y="Income", data=df, palette="Set1")
plt.title("Income vs Campaign Response")
plt.show()

# %% cell 22
plt.figure(figsize=(7, 5))
sns.countplot(x="Education", hue="Response", data=df, palette="pastel")
plt.title("Response by Education Level")
plt.show()

# %% cell 23
numeric_df = df.select_dtypes(include=[np.number])
plt.figure(figsize=(16, 12))
sns.heatmap(numeric_df.corr(), cmap="coolwarm", center=0, linewidths=0.3)
plt.title("Feature Correlation Heatmap")
plt.show()

# %% cell 24
top_corr = numeric_df.corr()["Response"].sort_values(ascending=False)
print(top_corr.head(12))

# %% cell 26
categorical_cols = df.select_dtypes(include="object").columns.tolist()
print(categorical_cols)

encoder = LabelEncoder()
for col in categorical_cols:
    df[col] = encoder.fit_transform(df[col])

df.head()

# %% cell 28
X = df.drop(columns=["Response"])
y = df["Response"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Train shape: {X_train.shape} | Test shape: {X_test.shape}")

# %% cell 30
smote = SMOTE(random_state=RANDOM_STATE)
X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)

print("Before SMOTE:", y_train.value_counts().to_dict())
print("After SMOTE :", pd.Series(y_train_res).value_counts().to_dict())

# %% cell 32
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    "XGBoost": xgb.XGBClassifier(
        n_estimators=300, use_label_encoder=False,
        eval_metric="logloss", random_state=RANDOM_STATE
    ),
    "LightGBM": lgb.LGBMClassifier(n_estimators=300, random_state=RANDOM_STATE, verbose=-1),
}

results = {}

for name, model in models.items():
    model.fit(X_train_res, y_train_res)
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    results[name] = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
    }

results_df = pd.DataFrame(results).T.sort_values(by="ROC-AUC", ascending=False)
results_df

# %% cell 33
results_df.plot(kind="bar", figsize=(14, 6), colormap="viridis")
plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.xticks(rotation=15)
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

# %% cell 35
param_grid = {
    "n_estimators": [200, 300, 400],
    "max_depth": [3, 4, 5, 6],
    "learning_rate": [0.01, 0.05, 0.1],
    "subsample": [0.8, 1.0],
}

xgb_base = xgb.XGBClassifier(
    use_label_encoder=False, eval_metric="logloss", random_state=RANDOM_STATE
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

grid_search = GridSearchCV(
    estimator=xgb_base,
    param_grid=param_grid,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1,
    verbose=1,
)

grid_search.fit(X_train_res, y_train_res)

print("Best Parameters:", grid_search.best_params_)
print(f"Best CV ROC-AUC: {grid_search.best_score_:.4f}")

best_model = grid_search.best_estimator_

# %% cell 37
y_pred_final = best_model.predict(X_test_scaled)
y_proba_final = best_model.predict_proba(X_test_scaled)[:, 1]

print(classification_report(y_test, y_pred_final))
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_proba_final):.4f}")

# %% cell 38
cm = confusion_matrix(y_test, y_pred_final)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Response", "Response"],
            yticklabels=["No Response", "Response"])
plt.title("Confusion Matrix — Tuned XGBoost")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.show()

# %% cell 39
fpr, tpr, _ = roc_curve(y_test, y_proba_final)
auc_score = roc_auc_score(y_test, y_proba_final)

plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, color="#C44E52", lw=2, label=f"ROC Curve (AUC = {auc_score:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", color="grey")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve — Tuned XGBoost")
plt.legend(loc="lower right")
plt.show()

# %% cell 41
importance = pd.Series(best_model.feature_importances_, index=X.columns)
importance = importance.sort_values(ascending=False).head(15)

plt.figure(figsize=(10, 8))
sns.barplot(x=importance.values, y=importance.index, palette="magma")
plt.title("Top 15 Feature Importances — Tuned XGBoost")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.show()
