import os
import pandas as pd
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score
)

os.umask(0o077)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data/processed"
MODEL_DIR = BASE_DIR / "models"

train = pd.read_csv(DATA_DIR / "train.csv")
val = pd.read_csv(DATA_DIR / "validation.csv")


def prepare_text(df):
    return (
        df["subject"].fillna("") + "\n" +
        df["body"].fillna("")
    )


X_train = prepare_text(train)
y_train = train["label"]

X_val = prepare_text(val)
y_val = val["label"]

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_features=15000,
        sublinear_tf=True
    )),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        C=1.0,
        random_state=42
    ))
])

print("Training Logistic Regression model...")

model.fit(X_train, y_train)

predictions = model.predict(X_val)

print("\nCareerOS - Logistic Regression")
print("-" * 50)

print(f"Accuracy: {accuracy_score(y_val, predictions):.2%}")
print(f"Macro F1: {f1_score(y_val, predictions, average='macro'):.4f}")

print("\nClassification Report")
print(classification_report(
    y_val,
    predictions,
    zero_division=0
))

MODEL_DIR.mkdir(parents=True, exist_ok=True)

path = MODEL_DIR / "logistic_regression.joblib"

joblib.dump(model, path)
path.chmod(0o600)

print(f"\nModel saved to: {path}")