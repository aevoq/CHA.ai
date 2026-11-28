"""YouTube Data API v3 collector (official API, needs YOUTUBE_API_KEY).

Quota (default 10,000 units/day): search.list = 100 units per call,
videos.list / channels.list / commentThreads.list = 1 unit each.
So ~1 search per query plus a few cheap lookups -> dozens of queries per day.
"""
from __future__ import annotations

import os
import re
from datetime import datetime, timedelta, timezone

import requests

from models import Item

API = "https://www.googleapis.com/youtube/v3"


def _get(endpoint: str, params: dict) -> dict:
    params = {**params, "key": os.environ["YOUTUBE_API_KEY"]}
    r = requests.get(f"{API}/{endpoint}", params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def parse_iso_duration(s: str) -> float | None:
    """'PT1M3S' -> 63.0"""
    m = re.fullmatch(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", s or "")
    if not m:
        return None
    d, h, mi, se = (int(x) if x else 0 for x in m.groups())
    return float(d * 86400 + h * 3600 + mi * 60 + se)


def _chunks(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def search(query: str, max_results: int = 50, published_within_days: int = 730,
           video_duration: str = "short", order: str = "relevance") -> list[Item]:
    """video_duration: 'short' (<4 min), 'medium' (4-20), 'any'."""
    after = (datetime.now(timezone.utc) - timedelta(days=published_within_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    ids: list[str] = []
    page_token = None
    while len(ids) < max_results:
        params = {"part": "id", "q": query, "type": "video", "maxResults": min(50, max_results - len(ids)),
                  "order": order, "publishedAfter": after, "videoDuration": video_duration}
        if page_token:
            params["pageToken"] = page_token
        data = _get("search", params)
        ids += [it["id"]["videoId"] for it in data.get("items", []) if it["id"].get("videoId")]
        page_token = data.get("nextPageToken")
        if not page_token:
            break

    items: list[Item] = []
    channel_ids: set[str] = set()
    for chunk in _chunks(ids, 50):
        data = _get("videos", {"part": "snippet,statistics,contentDetails", "id": ",".join(chunk)})
        for v in data.get("items", []):
            sn, st, cd = v["snippet"], v.get("statistics", {}), v.get("contentDetails", {})
            channel_ids.add(sn["channelId"])
            thumbs = sn.get("thumbnails", {})
            thumb = (thumbs.get("maxres") or thumbs.get("high") or thumbs.get("medium") or {}).get("url")
            items.append(Item(
                source="youtube", id=v["id"], url=f"https://www.youtube.com/watch?v={v['id']}",
                title=sn.get("title", ""), description=sn.get("description", "")[:2000],
                author=sn.get("channelTitle", ""), published_at=sn.get("publishedAt", ""),
                duration_s=parse_iso_duration(cd.get("duration", "")),
                views=_int(st.get("viewCount")), likes=_int(st.get("likeCount")),
                comments=_int(st.get("commentCount")), thumbnail_url=thumb, query=query,
                # stash channel id temporarily in author_followers lookup below
            ))
            items[-1]._channel = sn["channelId"]  # type: ignore[attr-defined]

    subs: dict[str, int | None] = {}
    for chunk in _chunks(list(channel_ids), 50):
        data = _get("channels", {"part": "statistics", "id": ",".join(chunk)})
        for c in data.get("items", []):
            st = c.get("statistics", {})
            subs[c["id"]] = None if st.get("hiddenSubscriberCount") else _int(st.get("subscriberCount"))
    for it in items:
        it.author_followers = subs.get(getattr(it, "_channel", ""), None)
        if hasattr(it, "_channel"):
            del it._channel  # type: ignore[attr-defined]
    return items


def add_top_comments(items: list[Item], per_item: int = 10) -> None:
    """Top comments are the best evidence of *why* people liked something. 1 unit per video."""
    for it in items:
        if it.source != "youtube" or not it.comments:
            continue
        try:
            data = _get("commentThreads", {"part": "snippet", "videoId": it.id, "order": "relevance",
                                           "maxResults": per_item, "textFormat": "plainText"})
            it.top_comments = [t["snippet"]["topLevelComment"]["snippet"]["textDisplay"][:400]
                               for t in data.get("items", [])]
        except requests.HTTPError:
            pass  # comments disabled etc.


def add_transcripts(items: list[Item], max_chars: int = 4000) -> None:
    """Optional: needs `pip install youtube-transcript-api`. Silently skips if unavailable."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError:
        return
    for it in items:
        if it.source != "youtube" or it.transcript:
            continue
        try:
            try:   # v1.x API
                fetched = YouTubeTranscriptApi().fetch(it.id)
                text = " ".join(s.text for s in fetched)
            except AttributeError:  # pre-1.0 API
                text = " ".join(s["text"] for s in YouTubeTranscriptApi.get_transcript(it.id))
            it.transcript = text[:max_chars]
        except Exception:
            pass


def _int(x) -> int | None:
    try:
        return int(x)
    except (TypeError, ValueError):
        return None
