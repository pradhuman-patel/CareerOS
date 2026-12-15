import os
import pandas as pd
from pathlib import Path

os.umask(0o077)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data/processed"

LABEL_MAPPING = {
    "APPLICATION_RECEIVED": "APPLICATION_UPDATE",
    "UNDER_REVIEW": "APPLICATION_UPDATE",
    "SCREENING": "INTERVIEW",
    "INTERVIEW": "INTERVIEW",
    "RECRUITER_OUTREACH": "JOB_OPPORTUNITY",
    "JOB_RECOMMENDATION": "JOB_OPPORTUNITY",
    "REJECTION": "REJECTION",
    "ACTION_REQUIRED": "ACTION_REQUIRED",
    "ASSESSMENT": "ASSESSMENT",
    "OFFER": "OFFER",
    "OTHER_JOB_RELATED": "OTHER_JOB_RELATED",
    "NON_JOB": "NON_JOB"
}

df = pd.read_csv(DATA_DIR / "dataset.csv")

df["original_label"] = df["label"]
df["label"] = df["original_label"].map(LABEL_MAPPING)

assert df["label"].notna().all(), "Unknown labels found"

output = DATA_DIR / "dataset_v2.csv"

df.to_csv(output, index=False)
output.chmod(0o600)

print("\nCareerOS - Dataset V2")
print("-" * 50)
print(f"Total emails: {len(df)}")
print(f"Target classes: {len(set(LABEL_MAPPING.values()))}")
print(f"Available classes: {df['label'].nunique()}")

print("\nLabel Distribution")
print(df["label"].value_counts())

print(f"\nDataset saved to: {output}")