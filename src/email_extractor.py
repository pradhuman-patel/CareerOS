import base64
import json
import os
from pathlib import Path
from bs4 import BeautifulSoup, Comment, Doctype, Declaration
from gmail_client import authenticate_gmail
import re
import time

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PATH = BASE_DIR / "data/raw/emails.json"

def clean_html(html):
    soup = BeautifulSoup(html, "html.parser")


    for node in soup.find_all(string=True):
        if isinstance(node, (Comment, Doctype, Declaration)):
            node.extract()

    for tag in soup(["script", "style", "head", "noscript"]):
        tag.decompose()

    for node in list(soup.find_all(string=True)):
        node.replace_with(re.sub(r"\s+", " ", str(node)))

    for tag in soup.find_all("br"):
        tag.replace_with("\n")

    for tag in soup.find_all("li"):
        tag.insert_before("\n• ")

    for tag in soup.find_all([
        "p", "div", "tr", "section",
        "h1", "h2", "h3", "h4", "table"
    ]):
        tag.insert_before("\n")
        tag.insert_after("\n")

    text = soup.get_text()
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()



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
            text = clean_html(text)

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

def fetch_emails(limit=500, query=""):
    service = authenticate_gmail()

    messages = []
    page_token = None

    while len(messages) < limit:
        response = service.users().messages().list(
            userId="me",
            q=query,
            maxResults=min(500, limit - len(messages)),
            pageToken=page_token
        ).execute(num_retries=8)

        messages.extend(response.get("messages", []))
        page_token = response.get("nextPageToken")

        if not page_token:
            break

    emails = []

    for index, message in enumerate(messages):
        email = service.users().messages().get(
            userId="me",
            id=message["id"],
            format="full"
        ).execute(num_retries=8)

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
        time.sleep(1)
    return emails


if __name__ == "__main__":
    os.umask(0o077)

    existing = []

    if OUTPUT_PATH.exists():
        existing = json.loads(OUTPUT_PATH.read_text())

    query = (
        '-in:sent -in:drafts '
        '{"coding challenge" "assessment" '
        '"offer letter" "under review" '
        '"application status" "thank you for applying" '
        '"unfortunately" "interview"}'
    )

    new_emails = fetch_emails(500, query)

    merged = {email["id"]: email for email in existing}

    for email in new_emails:
        merged[email["id"]] = email

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(
            list(merged.values()),
            file,
            indent=2,
            ensure_ascii=False
        )

    OUTPUT_PATH.chmod(0o600)

    print(f"Previous emails: {len(existing)}")
    print(f"New unique emails: {len(merged) - len(existing)}")
    print(f"Total emails: {len(merged)}")