"""YouTube Live broadcast creation using a stored OAuth refresh token."""
import io
import os
from datetime import datetime

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseUpload

CHANNEL_ID = os.getenv("YT_CHANNEL_ID", "UCm4tNJulTI86YjfkRCHBmLA")
STREAM_ID = os.getenv("YT_STREAM_ID", "")  # optional persistent liveStream id


def _service():
    creds = Credentials(
        token=None,
        refresh_token=os.environ["YT_REFRESH_TOKEN"],
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["YT_CLIENT_ID"],
        client_secret=os.environ["YT_CLIENT_SECRET"],
        scopes=["https://www.googleapis.com/auth/youtube.force-ssl"],
    )
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def verify_channel(yt) -> None:
    resp = yt.channels().list(part="id", mine=True).execute()
    ids = [c["id"] for c in resp.get("items", [])]
    if CHANNEL_ID not in ids:
        raise RuntimeError(f"Authenticated account is not channel {CHANNEL_ID}")


def create_broadcast(title: str, description: str, start: datetime,
                     thumb: bytes | None, thumb_mime: str = "image/jpeg") -> dict:
    """Create a public scheduled broadcast. Returns {id, url}."""
    yt = _service()
    verify_channel(yt)

    body = yt.liveBroadcasts().insert(
        part="snippet,status,contentDetails",
        body={
            "snippet": {
                "title": title,
                "description": description,
                "scheduledStartTime": start.isoformat(),
            },
            "status": {"privacyStatus": "public"},
            "contentDetails": {"enableAutoStart": True, "enableAutoStop": True},
        },
    ).execute()
    vid = body["id"]

    if STREAM_ID:
        yt.liveBroadcasts().bind(id=vid, part="id,contentDetails",
                                 streamId=STREAM_ID).execute()

    if thumb:
        yt.thumbnails().set(
            videoId=vid,
            media_body=MediaIoBaseUpload(io.BytesIO(thumb), mimetype=thumb_mime),
        ).execute()

    return {"id": vid, "url": f"https://youtu.be/{vid}"}


def list_broadcasts(since: datetime) -> list[dict]:
    """Channel broadcasts scheduled at or after *since*, newest first.

    Returns dicts with id, title, start (ISO, UTC) and lifecycle status,
    newest first.
    """
    yt = _service()
    items, token = [], None
    while True:
        resp = yt.liveBroadcasts().list(
            part="snippet,status",
            mine=True,
            maxResults=50,
            pageToken=token,
        ).execute()
        for b in resp.get("items", []):
            start = b.get("snippet", {}).get("scheduledStartTime", "")
            if start and datetime.fromisoformat(start.replace("Z", "+00:00")) >= since:
                items.append({
                    "id": b["id"],
                    "title": b["snippet"].get("title", ""),
                    "start": start,
                    "lifecycle": b.get("status", {}).get("lifeCycleStatus", ""),
                })
        token = resp.get("nextPageToken")
        if not token:
            break
    return sorted(items, key=lambda x: x["start"], reverse=True)

