"""One-off: obtain a YouTube refresh token for the plakat app.

Usage:
    YT_CLIENT_ID=... YT_CLIENT_SECRET=... python scripts/get_token.py

Opens a browser for consent (log in with the account that owns the church
channel), then prints the refresh token. Copy it into the plakat Secret as
YT_REFRESH_TOKEN. The client must be a "Desktop app" OAuth client and the
consent screen should be "In production", otherwise Google expires the token
after 7 days.
"""
import os
import sys

from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = ["https://www.googleapis.com/auth/youtube.force-ssl"]


def main() -> int:
    client_id = os.environ.get("YT_CLIENT_ID")
    client_secret = os.environ.get("YT_CLIENT_SECRET")
    if not client_id or not client_secret:
        print("Set YT_CLIENT_ID and YT_CLIENT_SECRET first.", file=sys.stderr)
        return 1

    flow = InstalledAppFlow.from_client_config(
        {"installed": {
            "client_id": client_id,
            "client_secret": client_secret,
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": ["http://localhost"],
        }},
        SCOPES,
    )
    # prompt=consent forces Google to return a refresh token every time.
    creds = flow.run_local_server(port=0, access_type="offline", prompt="consent")
    if not creds.refresh_token:
        print("No refresh token returned; revoke the app at "
              "myaccount.google.com/permissions and retry.", file=sys.stderr)
        return 2
    print("YT_REFRESH_TOKEN=" + creds.refresh_token)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
