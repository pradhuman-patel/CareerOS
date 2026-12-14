import json
import os
from pathlib import Path
from ollama_classifier import classify_email

os.umask(0o077)

BASE_DIR = Path(__file__).resolve().parent.parent

EMAILS_PATH = BASE_DIR / "data/raw/emails.json"
LABELS_PATH = BASE_DIR / "data/processed/labels.json"
OUTPUT_PATH = BASE_DIR / "data/processed/suggestions.json"

emails = json.loads(EMAILS_PATH.read_text())
labels = json.loads(LABELS_PATH.read_text())

suggestions = {}

if OUTPUT_PATH.exists():
    suggestions = json.loads(OUTPUT_PATH.read_text())

pending = [
    email for email in emails
    if email["id"] not in labels
    and email["id"] not in suggestions
]

print(f"Pending emails: {len(pending)}")

for index, email in enumerate(pending, 1):
    try:
        prediction = classify_email(
            email["subject"],
            email["body"]
        )

        suggestions[email["id"]] = prediction

        temp = OUTPUT_PATH.with_suffix(".tmp")
        temp.write_text(json.dumps(suggestions, indent=2))
        temp.replace(OUTPUT_PATH)

        print(f"{index}/{len(pending)} - {prediction}")

    except Exception as error:
        print(f"Classification failed: {error}")
        break

print(f"Total AI suggestions saved: {len(suggestions)}")