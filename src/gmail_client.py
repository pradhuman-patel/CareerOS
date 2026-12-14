from pathlib import Path
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

BASE_DIR = Path(__file__).resolve().parent.parent

SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]

CREDENTIALS_PATH = BASE_DIR / "credentials/credentials.json"
TOKEN_PATH = BASE_DIR / "credentials/token.json"


def authenticate_gmail():
    creds = None

    if TOKEN_PATH.exists():
        creds = Credentials.from_authorized_user_file(
            str(TOKEN_PATH), SCOPES
        )

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                str(CREDENTIALS_PATH), SCOPES
            )
            creds = flow.run_local_server(port=0)

        TOKEN_PATH.write_text(creds.to_json())
        TOKEN_PATH.chmod(0o600)

    return build("gmail", "v1", credentials=creds)


if __name__ == "__main__":
    service = authenticate_gmail()

    profile = service.users().getProfile(userId="me").execute()

    print("Gmail connected successfully!")
    print("Email:", profile["emailAddress"])
    print("Total messages:", profile["messagesTotal"])