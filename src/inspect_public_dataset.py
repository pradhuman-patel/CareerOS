import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    BASE_DIR / "data/raw/public/general_emails.csv"
)

print("Total emails:", len(df))

print("\nCase Types:")
print(df["case_kind"].value_counts())

print("\nMissing Values:")
print(df[["subject", "body"]].isna().sum())

print("\nDuplicate Emails:")
print(df.duplicated(subset=["subject", "body"]).sum())

print("\nSample Emails:")

for _, row in df.sample(5, random_state=42).iterrows():
    print("-" * 50)
    print("Subject:", row["subject"])
    print("Case:", row["case_kind"])
    print("Body:", str(row["body"])[:1000])