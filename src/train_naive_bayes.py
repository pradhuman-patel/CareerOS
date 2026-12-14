import os
import pandas as pd
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.utils.class_weight import compute_sample_weight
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

weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_features=15000,
        sublinear_tf=True
    )),
    ("classifier", MultinomialNB(alpha=0.5))
])

print("Training Naive Bayes model...")

model.fit(
    X_train,
    y_train,
    classifier__sample_weight=weights
)

predictions = model.predict(X_val)

print("\nCareerOS - Naive Bayes")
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

path = MODEL_DIR / "naive_bayes.joblib"

joblib.dump(model, path)
path.chmod(0o600)

print(f"\nModel saved to: {path}")