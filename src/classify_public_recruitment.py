import os
import pandas as pd
from pathlib import Path
from ollama_classifier import classify_email

os.umask(0o077)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data/processed"

INPUT = DATA_DIR / "public_recruitment_clean.csv"
OUTPUT = DATA_DIR / "recruitment_suggestions.csv"

PILOT = False

MAPPING = {
    "APPLICATION_RECEIVED": "APPLICATION_UPDATE",
    "UNDER_REVIEW": "APPLICATION_UPDATE",
    "SCREENING": "INTERVIEW",
    "RECRUITER_OUTREACH": "JOB_OPPORTUNITY",
    "JOB_RECOMMENDATION": "JOB_OPPORTUNITY"
}

df = pd.read_csv(INPUT).fillna("")

if PILOT:
    df = pd.concat([
        group.sample(min(20, len(group)), random_state=42)
        for _, group in df.groupby("original_label")
    ])

results = (
    pd.read_csv(OUTPUT).fillna("").to_dict("records")
    if OUTPUT.exists() else []
)

completed = {row["id"] for row in results}

pending = df[~df["id"].isin(completed)]

print(f"Pending emails: {len(pending)}")

for index, (_, row) in enumerate(pending.iterrows(), 1):

    prediction = classify_email(
        row["subject"],
        row["body"]
    )

    prediction = MAPPING.get(prediction, prediction)

    record = row.to_dict()
    record["suggested_label"] = prediction
    record["verified"] = False

    results.append(record)

    temp = OUTPUT.with_suffix(".tmp")
    pd.DataFrame(results).to_csv(temp, index=False)
    temp.replace(OUTPUT)

    print(f"{index}/{len(pending)} - {prediction}")

print("\nLabel Distribution")
print(pd.DataFrame(results)["suggested_label"].value_counts())

print(f"\nTotal classified: {len(results)}")