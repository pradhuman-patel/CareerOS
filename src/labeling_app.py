import json
import os
import streamlit as st
from pathlib import Path
from ollama_classifier import classify_email
os.umask(0o077)

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = BASE_DIR / "data/raw/emails.json"
OUTPUT_PATH = BASE_DIR / "data/processed/labels.json"

LABELS = [
    "NON_JOB",
    "APPLICATION_RECEIVED",
    "UNDER_REVIEW",
    "RECRUITER_OUTREACH",
    "SCREENING",
    "ASSESSMENT",
    "INTERVIEW",
    "ACTION_REQUIRED",
    "OFFER",
    "REJECTION",
    "JOB_RECOMMENDATION",
    "OTHER_JOB_RELATED",
    "NEEDS_REVIEW"
]

st.set_page_config(page_title="CareerOS", layout="wide")
st.title("CareerOS — Email Labeling Lab")

emails = json.loads(INPUT_PATH.read_text())

labels = {}

if OUTPUT_PATH.exists():
    labels = json.loads(OUTPUT_PATH.read_text())

if not emails:
    st.warning("No emails found.")
    st.stop()

if "index" not in st.session_state:
    st.session_state.index = next(
        (i for i, e in enumerate(emails)
         if e["id"] not in labels),
        0
    )

index = st.session_state.index
email = emails[index]

completed = sum(e["id"] in labels for e in emails)

st.progress(completed / len(emails))
st.write(f"Labeled: {completed}/{len(emails)}")
st.divider()

st.subheader(f"Email {index + 1} of {len(emails)}")

st.text(f"From: {email['sender']}")
st.text(f"Subject: {email['subject']}")
st.text(f"Date: {email['date']}")

st.text_area(
    "Email body",
    value=email["body"],
    height=300,
    disabled=True
)

existing = labels.get(email["id"])

label_key = f"label_{email['id']}"

if label_key not in st.session_state:
    if existing:
        st.session_state[label_key] = existing
    else:
        with st.spinner("AI is classifying email..."):
            try:
                st.session_state[label_key] = classify_email(
                    email["subject"],
                    email["body"]
                )
            except Exception:
                st.session_state[label_key] = "NEEDS_REVIEW"
                st.warning("Ollama unavailable. Select manually.")

st.subheader("Select Classification")

cols = st.columns(3)

for i, label in enumerate(LABELS):
    with cols[i % 3]:
        if st.button(
            label.replace("_", " ").title(),
            key=f"btn_{email['id']}_{label}",
            use_container_width=True,
            type="primary" if st.session_state[label_key] == label
            else "secondary"
        ):
            st.session_state[label_key] = label
            st.rerun()

selected = st.session_state[label_key]

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("Previous", disabled=index == 0):
        st.session_state.index -= 1
        st.rerun()

with col2:
    if st.button("Save & Next", disabled=selected is None):
        labels[email["id"]] = selected

        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

        temp = OUTPUT_PATH.with_suffix(".tmp")
        temp.write_text(json.dumps(labels, indent=2))
        temp.replace(OUTPUT_PATH)
        OUTPUT_PATH.chmod(0o600)

        st.session_state.index = min(
            index + 1, len(emails) - 1
        )
        st.rerun()

with col3:
    if st.button("Skip", disabled=index == len(emails) - 1):
        st.session_state.index += 1
        st.rerun()

if completed == len(emails):
    st.success("All emails reviewed!")