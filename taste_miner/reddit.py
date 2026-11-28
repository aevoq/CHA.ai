"""Reddit collector using the official OAuth API (app-only / client credentials).

Create a 'script' app at https://www.reddit.com/prefs/apps and set
REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET, REDDIT_USER_AGENT.
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timezone

import requests

from models import Item

_token: dict = {}


def _headers() -> dict:
    ua = os.environ.get("REDDIT_USER_AGENT", "taste-miner/0.1 (hackathon research)")
    if not _token or _token["exp"] < time.time():
        r = requests.post("https://www.reddit.com/api/v1/access_token",
                          auth=(os.environ["REDDIT_CLIENT_ID"], os.environ["REDDIT_CLIENT_SECRET"]),
                          data={"grant_type": "client_credentials"}, headers={"User-Agent": ua}, timeout=30)
        r.raise_for_status()
        j = r.json()
        _token.update(access=j["access_token"], exp=time.time() + j.get("expires_in", 3600) - 60)
    return {"Authorization": f"bearer {_token['access']}", "User-Agent": ua}


def _get(path: str, params: dict | None = None):
    r = requests.get(f"https://oauth.reddit.com{path}", params=params or {}, headers=_headers(), timeout=30)
    r.raise_for_status()
    time.sleep(0.7)  # stay well under the rate limit
    return r.json()


def top_posts(subreddit: str, timeframe: str = "year", limit: int = 100, videos_only: bool = True) -> list[Item]:
    items: list[Item] = []
    after = None
    while len(items) < limit:
        data = _get(f"/r/{subreddit}/top", {"t": timeframe, "limit": 100, "after": after, "raw_json": 1})
        children = data["data"]["children"]
        if not children:
            break
        for c in children:
            p = c["data"]
            vid = ((p.get("media") or {}).get("reddit_video") or {})
            is_video = p.get("is_video") or "youtube.com" in p.get("url", "") or "youtu.be" in p.get("url", "")
            if videos_only and not is_video:
                continue
            thumb = p.get("thumbnail") if str(p.get("thumbnail", "")).startswith("http") else None
            items.append(Item(
                source="reddit", id=p["id"], url=p.get("url") or f"https://reddit.com{p['permalink']}",
                title=p.get("title", ""), description=(p.get("selftext") or "")[:2000],
                author=p.get("author", ""),
                published_at=datetime.fromtimestamp(p["created_utc"], timezone.utc).isoformat(),
                duration_s=vid.get("duration"), likes=p.get("score"), comments=p.get("num_comments"),
                author_followers=p.get("subreddit_subscribers"),  # audience size of the venue
                thumbnail_url=thumb, query=f"r/{subreddit}",
            ))
            if len(items) >= limit:
                break
        after = data["data"].get("after")
        if not after:
            break
    return items


def add_top_comments(items: list[Item], per_item: int = 10) -> None:
    for it in items:
        if it.source != "reddit":
            continue
        try:
            data = _get(f"/comments/{it.id}", {"sort": "top", "limit": per_item, "depth": 1, "raw_json": 1})
            it.top_comments = [c["data"].get("body", "")[:400] for c in data[1]["data"]["children"]
                               if c.get("kind") == "t1"][:per_item]
        except Exception:
            pass
