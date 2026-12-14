import json
import csv
import re
import os
from pathlib import Path
from collections import Counter, defaultdict
from preprocessing import clean_email

os.umask(0o077)

BASE_DIR = Path(__file__).resolve().parent.parent

EMAILS_PATH = BASE_DIR / "data/raw/emails.json"
LABELS_PATH = BASE_DIR / "data/processed/labels.json"
OUTPUT_PATH = BASE_DIR / "data/processed/dataset.csv"

emails = json.loads(EMAILS_PATH.read_text())
labels = json.loads(LABELS_PATH.read_text())

groups = defaultdict(list)
stats = Counter()
dataset = []


def is_incomplete(body):
    text = re.sub(r"\[LINK\]", "", body)
    text = re.sub(r"(?m)^[-_=\s]+$", "", text)
    text = text.strip()

    if not text:
        return True

    if re.fullmatch(
        r"Your update from [^\n]+",
        text,
        flags=re.I
    ):
        return True

    return False


for email in emails:
    label = labels.get(email["id"])

    if not label or label == "NEEDS_REVIEW":
        stats["Unverified"] += 1
        continue

    body = clean_email(email["body"])
    subject = email["subject"].strip()

    if is_incomplete(body):
        stats["Incomplete"] += 1
        continue

    key = re.sub(
        r"\s+", " ", subject + " " + body
    ).strip().lower()

    groups[key].append({
        "id": email["id"],
        "thread_id": email["thread_id"],
        "subject": subject,
        "body": body,
        "label": label
    })


for records in groups.values():
    unique_labels = {record["label"] for record in records}

    if len(unique_labels) > 1:
        stats["Conflicting labels"] += len(records)
        continue

    dataset.append(records[0])
    stats["Duplicates"] += len(records) - 1


OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "id", "thread_id", "subject", "body", "label"
        ]
    )

    writer.writeheader()
    writer.writerows(dataset)

OUTPUT_PATH.chmod(0o600)

print("\nCareerOS Dataset Preparation")
print("-" * 50)
print(f"Original emails:     {len(emails)}")
print(f"Unverified:          {stats['Unverified']}")
print(f"Incomplete:          {stats['Incomplete']}")
print(f"Duplicates:          {stats['Duplicates']}")
print(f"Conflicting labels:  {stats['Conflicting labels']}")
print(f"Training candidates: {len(dataset)}")

print("\nFinal Label Distribution")
print("-" * 50)

counts = Counter(record["label"] for record in dataset)

for label, count in counts.most_common():
    print(f"{label:<25} {count:>3}")

print(f"\nDataset saved to: {OUTPUT_PATH}")