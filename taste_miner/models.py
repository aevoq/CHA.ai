"""Shared data model for collected posts."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional


@dataclass
class Item:
    source: str                      # "youtube" | "reddit" | "manual"
    id: str                          # unique within source
    url: str
    title: str
    description: str = ""
    author: str = ""
    published_at: str = ""           # ISO 8601
    duration_s: Optional[float] = None
    views: Optional[int] = None      # YouTube/manual views; Reddit has none
    likes: Optional[int] = None      # likes / upvote score
    comments: Optional[int] = None
    author_followers: Optional[int] = None
    thumbnail_url: Optional[str] = None
    transcript: Optional[str] = None
    top_comments: list[str] = field(default_factory=list)
    query: str = ""                  # search query / subreddit / list it came from
    frames: list[str] = field(default_factory=list)  # local paths to sampled frames
    # filled in by scoring
    score: Optional[float] = None
    tier: Optional[str] = None       # "hit" | "baseline" | "middle"

    @property
    def key(self) -> str:
        return f"{self.source}:{self.id}"


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def items_to_rows(items: Iterable[Item]) -> list[dict]:
    return [asdict(i) for i in items]


def rows_to_items(rows: Iterable[dict]) -> list[Item]:
    return [Item(**r) for r in rows]
