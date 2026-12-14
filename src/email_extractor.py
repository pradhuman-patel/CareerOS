import base64
import json
import os
from pathlib import Path
from bs4 import BeautifulSoup
from gmail_client import authenticate_gmail

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PATH = BASE_DIR / "data/raw/emails.json"


def extract_body(payload):
    if payload.get("filename"):
        return ""

    mime_type = payload.get("mimeType", "")
    data = payload.get("body", {}).get("data")

    if data and mime_type in ("text/plain", "text/html"):
        text = base64.urlsafe_b64decode(
            data + "=" * (-len(data) % 4)
        ).decode("utf-8", errors="replace")

        if mime_type == "text/html":
            text = BeautifulSoup(text, "html.parser").get_text(" ")

        return text

    parts = payload.get("parts", [])

    if mime_type == "multipart/alternative":
        parts = sorted(
            parts,
            key=lambda p: p.get("mimeType") != "text/plain"
        )

        for part in parts:
            text = extract_body(part)
            if text:
                return text

        return ""

    return "\n".join(extract_body(part) for part in parts)


def fetch_emails(limit=100):
    service = authenticate_gmail()

    response = service.users().messages().list(
        userId="me",
        labelIds=["INBOX"],
        maxResults=limit
    ).execute()

    messages = response.get("messages", [])
    emails = []

    for index, message in enumerate(messages):
        email = service.users().messages().get(
            userId="me",
            id=message["id"],
            format="full"
        ).execute()

        payload = email["payload"]

        headers = {
            h["name"].lower(): h["value"]
            for h in payload.get("headers", [])
        }

        emails.append({
            "id": email["id"],
            "thread_id": email["threadId"],
            "sender": headers.get("from", ""),
            "subject": headers.get("subject", ""),
            "date": headers.get("date", ""),
            "body": extract_body(payload) or email.get("snippet", ""),
            "label": None
        })

        print(f"Extracted {index + 1}/{len(messages)} emails")

    return emails


if __name__ == "__main__":
    os.umask(0o077)

    emails = fetch_emails(100)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(emails, file, indent=2, ensure_ascii=False)

    OUTPUT_PATH.chmod(0o600)

    print(f"\nSuccessfully saved {len(emails)} emails.")
    print(f"Location: {OUTPUT_PATH}")