"""Decide which posts over-performed.

Raw view counts mostly measure channel size, so we score each post *relative to
its peers in the same query/subreddit* on three signals (where available):
  reach     log(views or upvotes per day since posting)
  outlier   log(views / followers)  - did it beat the channel's usual audience?
  resonance (likes + comments) / views - did people act on it?
Each signal is z-scored within the group and averaged. Top fraction = "hit",
bottom fraction = "baseline". Comparing the two (not just studying hits) is what
stops the guide from listing things that every video does.
"""
from __future__ import annotations

import math
import statistics
from collections import defaultdict
from datetime import datetime, timezone

from models import Item


def _age_days(published_at: str) -> float:
    try:
        dt = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(1.0, (datetime.now(timezone.utc) - dt).total_seconds() / 86400)
    except ValueError:
        return 365.0


def _signals(it: Item) -> dict[str, float]:
    s: dict[str, float] = {}
    age = _age_days(it.published_at)
    primary = it.views if it.views is not None else it.likes  # Reddit: upvotes stand in for reach
    if primary:
        s["reach"] = math.log1p(primary / age)
        if it.author_followers:
            s["outlier"] = math.log1p(primary / max(it.author_followers, 1000))
    if it.views and (it.likes is not None or it.comments is not None):
        s["resonance"] = ((it.likes or 0) + (it.comments or 0)) / it.views
    elif it.likes and it.comments is not None:  # Reddit: discussion per upvote
        s["resonance"] = it.comments / max(it.likes, 1)
    return s


def score_items(items: list[Item], hit_frac: float = 0.3, baseline_frac: float = 0.3, min_group: int = 6) -> None:
    groups: dict[str, list[Item]] = defaultdict(list)
    for it in items:
        if it.source == "manual":
            it.tier, it.score = "hit", None  # hand-picked exemplars
            continue
        groups[it.query].append(it)

    for members in groups.values():
        sigs = [_signals(it) for it in members]
        names = {k for s in sigs for k in s}
        stats = {}
        for n in names:
            vals = [s[n] for s in sigs if n in s]
            if len(vals) >= 2:
                stats[n] = (statistics.mean(vals), statistics.pstdev(vals) or 1.0)
        for it, s in zip(members, sigs):
            zs = [(s[n] - stats[n][0]) / stats[n][1] for n in s if n in stats]
            it.score = round(sum(zs) / len(zs), 3) if zs else None

        ranked = sorted((m for m in members if m.score is not None), key=lambda m: m.score, reverse=True)
        if len(ranked) < min_group:  # too few to contrast reliably
            for m in members:
                m.tier = "middle"
            continue
        n_hit = max(1, round(len(ranked) * hit_frac))
        n_base = max(1, round(len(ranked) * baseline_frac))
        for i, m in enumerate(ranked):
            m.tier = "hit" if i < n_hit else "baseline" if i >= len(ranked) - n_base else "middle"
