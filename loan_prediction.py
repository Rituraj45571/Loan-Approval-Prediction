import pandas as pd
import numpy as np

from pathlib import Path

# Load dataset
BASE_DIR = Path(__file__).resolve().parent
csv_path = BASE_DIR / "loan_approval_prediction.csv"

df = pd.read_csv(csv_path)

print("Original Dataset Shape:", df.shape)

# Step 1: Remove Loan_ID
df = df.drop("Loan_ID", axis=1)

# Step 2: Convert Dependents into numerical values
df["Dependents"] = df["Dependents"].replace("3+", "3").astype(int)

# Step 3: Encode target variable
df["Loan_Status"] = df["Loan_Status"].map({
    "Y": 1,
    "N": 0
})

# Step 4: Convert categorical columns into numerical columns
df = pd.get_dummies(
    df,
    columns=[
        "Gender",
        "Married",
        "Education",
        "Self_Employed",
        "Property_Area"
    ],
    dtype=int
)

# Step 5: Check processed dataset
print("\nProcessed Dataset:")
print(df.head())

print("\nNew Dataset Shape:")
print(df.shape)

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum().sum())

print("\nData Preprocessing Completed Successfully!")
# =====================================
# STAGE 3: EXPLORATORY DATA ANALYSIS
# =====================================

import matplotlib.pyplot as plt
import seaborn as sns

# Reload original dataset for EDA
eda_df = pd.read_csv(csv_path)

# 1. Loan Approval Distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=eda_df, x="Loan_Status")
plt.title("Loan Approval Distribution")
plt.xlabel("Loan Status")
plt.ylabel("Number of Applicants")
plt.show()


# 2. Credit History vs Loan Approval
plt.figure(figsize=(7, 4))
sns.countplot(data=eda_df, x="Credit_History", hue="Loan_Status")
plt.title("Credit History vs Loan Approval")
plt.xlabel("Credit History")
plt.ylabel("Number of Applicants")
plt.show()


# 3. Education vs Loan Approval
plt.figure(figsize=(7, 4))
sns.countplot(data=eda_df, x="Education", hue="Loan_Status")
plt.title("Education vs Loan Approval")
plt.xlabel("Education")
plt.ylabel("Number of Applicants")
plt.show()


# 4. Gender vs Loan Approval
plt.figure(figsize=(7, 4))
sns.countplot(data=eda_df, x="Gender", hue="Loan_Status")
plt.title("Gender vs Loan Approval")
plt.xlabel("Gender")
plt.ylabel("Number of Applicants")
plt.show()


# 5. Applicant Income Distribution
plt.figure(figsize=(7, 4))
sns.histplot(data=eda_df, x="ApplicantIncome", kde=True)
plt.title("Applicant Income Distribution")
plt.xlabel("Applicant Income")
plt.show()


# 6. Loan Amount Distribution
plt.figure(figsize=(7, 4))
sns.histplot(data=eda_df, x="LoanAmount", kde=True)
plt.title("Loan Amount Distribution")
plt.xlabel("Loan Amount")
plt.show()

print("EDA Completed Successfully!")
# ==========================================
# STAGE 4: FEATURE SELECTION AND MODEL TRAINING
# ==========================================

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Separate features and target
X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# Define three machine learning models
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

# Train and evaluate models
results = {}

for name, model in models.items():

    print("\n================================")
    print(name)
    print("================================")

    # Train model
    model.fit(X_train, y_train)

    # Predict results
    predictions = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, predictions)

    results[name] = accuracy

    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

# Compare models
print("\n========== MODEL COMPARISON ==========")

for name, accuracy in results.items():
    print(name, ":", round(accuracy * 100, 2), "%")

best_model_name = max(results, key=results.get)

print("\nBest Performing Model:", best_model_name)

print("\nMODEL TRAINING COMPLETED SUCCESSFULLY!")
# =====================================
# STAGE 5: SAVE BEST MODEL
# =====================================

import joblib

# Select best model
best_model = models[best_model_name]

# Save trained model
joblib.dump(best_model, BASE_DIR / "loan_approval_model.pkl")

# Save feature column names
joblib.dump(list(X.columns), BASE_DIR / "model_features.pkl")

print("\nBest Model:", best_model_name)
print("Model saved successfully!")