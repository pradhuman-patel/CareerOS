import os
import re
import pandas as pd
from pathlib import Path
from preprocessing import clean_email

os.umask(0o077)

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT = BASE_DIR / "data/raw/public/data.csv"
OUTPUT = BASE_DIR / "data/processed/public_recruitment.csv"

df = pd.read_csv(INPUT)


def redact_text(text):
    text = re.sub(
        r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}",
        "[EMAIL]",
        text
    )

    text = re.sub(
        r"https?://[^\s<>]+",
        "[LINK]",
        text
    )

    text = re.sub(
        r"(?<!\w)(?:\+1[-.\s]?)?"
        r"(?:\(\d{3}\)|\d{3})[-.\s]?"
        r"\d{3}[-.\s]?\d{4}(?!\w)",
        "[PHONE]",
        text
    )

    return text


records = []

for index, row in df.iterrows():

    text = str(row["text"]).replace("\r\n", "\n")

    subject, _, body = text.partition("\n")

    subject = re.sub(
        r"^Subject:\s*",
        "",
        subject,
        flags=re.I
    )

    subject = redact_text(subject.strip())
    body = redact_text(clean_email(body))

    records.append({
        "id": f"dedsec_{index + 1}",
        "subject": subject,
        "body": body,
        "original_label": row["label"],
        "label": "NEEDS_REVIEW",
        "source": "dedsec995",
        "verified": False
    })

result = pd.DataFrame(records)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

result.to_csv(OUTPUT, index=False)
OUTPUT.chmod(0o600)

print("\nCareerOS - Public Recruitment Dataset")
print("-" * 50)
print(f"Original emails: {len(df)}")
print(f"Processed emails: {len(result)}")
print(f"Empty bodies: {result['body'].str.strip().eq('').sum()}")
print(f"Duplicate emails: {result.duplicated(['subject', 'body']).sum()}")

print("\nOriginal Label Distribution")
print(result["original_label"].value_counts())

print(f"\nDataset saved to: {OUTPUT}")