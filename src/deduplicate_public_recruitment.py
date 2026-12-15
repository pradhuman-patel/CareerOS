import os
import pandas as pd
from pathlib import Path

os.umask(0o077)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data/processed"

df = pd.read_csv(
    DATA_DIR / "public_recruitment.csv"
).fillna("")

original_count = len(df)

df = df[df["body"].str.strip() != ""]

empty_removed = original_count - len(df)

before = len(df)

df = df.drop_duplicates(
    subset=["subject", "body"],
    keep="first"
)

duplicates_removed = before - len(df)

df = df.reset_index(drop=True)

output = DATA_DIR / "public_recruitment_clean.csv"

df.to_csv(output, index=False)
output.chmod(0o600)

print("CareerOS - Public Dataset Cleaning")
print("-" * 50)
print(f"Original emails: {original_count}")
print(f"Empty emails removed: {empty_removed}")
print(f"Duplicates removed: {duplicates_removed}")
print(f"Remaining emails: {len(df)}")

print("\nOriginal Label Distribution")
print(df["original_label"].value_counts())

print(f"\nSaved to: {output}")
