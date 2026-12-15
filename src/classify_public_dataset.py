import os
import pandas as pd
from pathlib import Path
from ollama_classifier import classify_email
from preprocessing import clean_email

os.umask(0o077)

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT = BASE_DIR / "data/raw/public/general_emails.csv"
OUTPUT = BASE_DIR / "data/processed/public_suggestions.csv"

MAPPING = {
    "APPLICATION_RECEIVED": "APPLICATION_UPDATE",
    "UNDER_REVIEW": "APPLICATION_UPDATE",
    "SCREENING": "INTERVIEW",
    "RECRUITER_OUTREACH": "JOB_OPPORTUNITY",
    "JOB_RECOMMENDATION": "JOB_OPPORTUNITY"
}

df = pd.read_csv(INPUT).fillna("")

if OUTPUT.exists():
    results = pd.read_csv(OUTPUT).to_dict("records")
else:
    results = []

completed = {str(row["id"]) for row in results}

for index, row in df.iterrows():

    email_id = f"sinabis_{row['idx']}"

    if email_id in completed:
        continue

    body = clean_email(row["body"])

    prediction = classify_email(row["subject"], body)
    prediction = MAPPING.get(prediction, prediction)

    results.append({
        "id": email_id,
        "thread_id": f"sinabis_{row['case_id']}",
        "subject": row["subject"],
        "body": body,
        "suggested_label": prediction,
        "source": "sinabis",
        "verified": False
    })

    temp = OUTPUT.with_suffix(".tmp")
    pd.DataFrame(results).to_csv(temp, index=False)
    temp.replace(OUTPUT)

    print(f"{index + 1}/{len(df)} - {prediction}")

print("\nLabel Distribution")
print(pd.DataFrame(results)["suggested_label"].value_counts())