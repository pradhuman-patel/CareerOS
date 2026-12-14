import re
import html
import unicodedata
from bs4 import BeautifulSoup, Comment, Doctype, Declaration


def remove_jobright_noise(text):
    if "Jobright Instant Alert" not in text:
        return text.strip()

    text = text[text.index("Jobright Instant Alert"):]

    text = re.split(
        r"(?im)^Apply Faster with Autofill",
        text,
        maxsplit=1
    )[0]

    noise = [
        "Always be the first to apply",
        "APPLY NOW",
        "View More Opportunities",
        "Install Autofill",
        "Happy Job Hunting,",
        "The Jobright.ai Team"
    ]

    for line in noise:
        text = re.sub(
            rf"(?im)^[ \t]*{re.escape(line)}[ \t]*$",
            "",
            text
        )

    return text.strip()


def remove_html(text):
    text = re.sub(
        r"<!--.*?-->",
        "",
        text,
        flags=re.S
    )

    text = re.sub(
        r"\[if\s+mso\].*?\[endif\]>?",
        "",
        text,
        flags=re.S | re.I
    )

    text = re.sub(
        r'(?i)html PUBLIC\s+"[^"]*"\s+"[^"]*"',
        "",
        text
    )

    if re.search(
        r"</?(?:html|body|div|p|table|td|tr|span|a|br|strong|style|img|script|li|ul|b|i)\b",
        text,
        re.I
    ):
        soup = BeautifulSoup(text, "html.parser")

        for node in soup.find_all(string=True):
            if isinstance(node, (Comment, Doctype, Declaration)):
                node.extract()

        for tag in soup([
            "script", "style", "head", "noscript"
        ]):
            tag.decompose()

        text = soup.get_text(separator="\n")

    return text


def remove_quoted_text(text):
    patterns = [
        r"^On .{1,300} wrote:[ \t]*$",
        r"^-+\s*Original Message\s*-+[ \t]*$",
        r"^-+\s*Forwarded message\s*-+[ \t]*$"
    ]

    for pattern in patterns:
        parts = re.split(
            pattern,
            text,
            maxsplit=1,
            flags=re.I | re.M
        )

        if parts[0].strip():
            text = parts[0]

    cleaned = re.sub(r"(?m)^[ \t]*>.*$", "", text)

    return cleaned if cleaned.strip() else text


def remove_footer(text):
    patterns = [
        r"^This email was intended for\b.*",
        r"^You are receiving this email because\b.*",
        r"^Invitation from Google Calendar:.*",
        r"^Update Job Alert Preference.*",
        r"^Unsubscribe[ \t]*$",
        r"^You can unsubscribe here\b.*",
        r"^Connect with us on social media.*",
        r"^Copyright\s+©?\s*\d{4}.*",
        r"^All rights reserved[.\s]*$"
    ]

    for pattern in patterns:
        parts = re.split(
            pattern,
            text,
            maxsplit=1,
            flags=re.I | re.M
        )

        if parts[0].strip():
            text = parts[0]

    return text.strip()


def fix_text_spacing(text):
    text = re.sub(
        r"(?<=[a-z])[!?](?=[A-Z])",
        lambda m: m.group() + " ",
        text
    )

    text = re.sub(
        r"(?<=[a-z]),(?=[A-Z])",
        ", ",
        text
    )

    fields = [
        "Job Title:",
        "Req#:",
        "Requisition ID:",
        "Job Location:"
    ]

    for field in fields:
        text = re.sub(
            rf"(?<!\n){re.escape(field)}",
            "\n" + field,
            text
        )

    return text


def clean_email(body):
    text = html.unescape(body or "")

    text = unicodedata.normalize("NFC", text)

    text = re.sub(r"\r\n?", "\n", text)

    text = re.sub(
        r"[\u200b-\u200f\ufeff]",
        "",
        text
    )

    text = remove_html(text)

    text = re.sub(
        r"https?://[^\s<>]+",
        "[LINK]",
        text
    )

    text = remove_quoted_text(text)
    text = remove_jobright_noise(text)
    text = remove_footer(text)
    text = fix_text_spacing(text)

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"(?m)^[ \t]+|[ \t]+$", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()