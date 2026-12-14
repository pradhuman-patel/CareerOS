import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data/processed"
MODEL_DIR = BASE_DIR / "models"

test = pd.read_csv(DATA_DIR / "test.csv")

model = joblib.load(MODEL_DIR / "linear_svm.joblib")

X_test = (
    test["subject"].fillna("") + "\n" +
    test["body"].fillna("")
)

y_test = test["label"]

predictions = model.predict(X_test)

print("\nCareerOS - Final Test Evaluation")
print("-" * 50)

print(f"Total emails: {len(test)}")
print(f"Accuracy: {accuracy_score(y_test, predictions):.2%}")
print(f"Macro F1: {f1_score(y_test, predictions, average='macro'):.4f}")

print("\nClassification Report")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

print("\nConfusion Matrix")

classes = model.classes_

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=classes
)

print(pd.DataFrame(
    matrix,
    index=classes,
    columns=classes
))

test["predicted_label"] = predictions

incorrect = test[
    test["label"] != test["predicted_label"]
]

print(f"\nIncorrect predictions: {len(incorrect)}")

for _, row in incorrect.iterrows():
    print("-" * 50)
    print(f"Subject: {row['subject']}")
    print(f"Actual: {row['label']}")
    print(f"Predicted: {row['predicted_label']}")
    print(f"\nBody:\n{row['body']}")
    print("-" * 50)