import json
from pathlib import Path
from collections import Counter
from ollama_classifier import LABELS

BASE_DIR = Path(__file__).resolve().parent.parent

emails = json.loads(
    (BASE_DIR / "data/raw/emails.json").read_text()
)

labels = json.loads(
    (BASE_DIR / "data/processed/labels.json").read_text()
)

counts = Counter(
    labels.get(email["id"], "UNLABELED")
    for email in emails
)

print("\nCareerOS Dataset Analysis")
print("-" * 50)

print(f"Total emails: {len(emails)}")
print(f"Labeled: {len(emails) - counts['UNLABELED']}")
print(f"Unlabeled: {counts['UNLABELED']}")

print("\nLabel Distribution")
print("-" * 50)

for label in LABELS:
    count = counts[label]
    print(f"{label:<25} {count:>3}  {'█' * count}")

print("\nMissing Categories")

for label in LABELS:
    if label != "NEEDS_REVIEW" and counts[label] == 0:
        print(label)