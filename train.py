
# Import libraries

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# 1. Load dataset

df = pd.read_csv("dataset/creditcard.csv")

print("Dataset loaded successfully")
print(df.head())

# 2. Check dataset

print("\nDataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum().sum())

print("\nFraud Distribution:")
print(df["Class"].value_counts())

# 3. Separate input and output

X = df.drop("Class", axis=1)
y = df["Class"]

# 4. Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Create model

model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# 6. Train model

print("\nTraining model...")

model.fit(X_train, y_train)

# 7. Predict

y_pred = model.predict(X_test)

y_probability = model.predict_proba(X_test)[:, 1]

# 8. Evaluate model

print("\nClassification Report:")

print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")

print(confusion_matrix(y_test, y_pred))

print("\nROC AUC Score:")

print(roc_auc_score(y_test, y_probability))

# 9. Save model and feature names

joblib.dump(
    {
        "model": model,
        "features": X.columns.tolist()
    },
    "model.pkl"
)

print("\nModel saved successfully!")
