"""Per-post analysis: turn each post into a structured breakdown of *how* it works."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from llm import ask_json, image_block_from_file, image_block_from_url
from models import Item, read_jsonl, write_jsonl

HOOK_TYPES = ["visual_surprise", "bold_claim", "question", "in_medias_res", "direct_address",
              "pattern_interrupt", "relatable_situation", "reveal_setup", "sound_first", "text_hook", "none"]
FORMATS_HINT = ("e.g. talking head, kinetic typography, product demo, mini-documentary, skit, "
                "POV, before/after, data reveal, montage, animation, unboxing, fake-ad parody, tutorial")

ANALYSIS_PROMPT = """You are a creative director breaking down a short video so a team can learn reusable craft moves from it.
You may only have the title, description, transcript, top comments and some frames — infer carefully and
say "unknown" rather than inventing details you can't support.

POST
source: {source} | query/venue: {query} | duration: {duration}
title: {title}
description: {description}
transcript (may be partial or missing): {transcript}
top comments (what real viewers reacted to):
{comments}
{frames_note}

Return ONLY a JSON object with exactly these keys:
{{
  "format": "short label ({formats_hint})",
  "hook_type": one of {hook_types},
  "hook": "what happens in the first ~3 seconds and why it stops the scroll",
  "structure": ["beat 1", "beat 2", "..."],
  "pacing": "slow" | "medium" | "fast" | "unknown",
  "tone": "a few words",
  "visual_style": "palette, framing, typography, motion - concrete",
  "audio": "voiceover / music / sound design / silence - concrete",
  "on_screen_text": "how text is used, if at all",
  "emotional_payload": "the one feeling it leaves the viewer with",
  "share_trigger": "why someone would send this to a friend, or 'none'",
  "brand_integration": "how the thing being promoted shows up (early/late, overt/subtle)",
  "what_viewers_praised": "summarise the comments' reasons, or 'unknown'",
  "steal_this": "ONE reusable, specific move another video could borrow",
  "weaknesses": "what holds it back",
  "confidence": "low" | "medium" | "high"
}}"""


def _analyze_one(it: Item, use_images: bool) -> dict:
    images = []
    if use_images:
        if it.frames:
            images = [image_block_from_file(p) for p in it.frames[:7]]
        elif it.thumbnail_url:
            images = [image_block_from_url(it.thumbnail_url)]
    frames_note = (f"{len(images)} image(s) attached: " +
                   ("frames at ~0.5s, 1.5s, 3s then spread across the video." if it.frames else "thumbnail only.")
                   ) if images else "No images available."
    prompt = ANALYSIS_PROMPT.format(
        source=it.source, query=it.query,
        duration=f"{it.duration_s:.0f}s" if it.duration_s else "unknown",
        title=it.title, description=(it.description or "")[:1200] or "(none)",
        transcript=(it.transcript or "(none)")[:3000],
        comments="\n".join(f"- {c}" for c in it.top_comments[:10]) or "(none)",
        frames_note=frames_note, formats_hint=FORMATS_HINT, hook_types=json.dumps(HOOK_TYPES),
    )
    result = ask_json(prompt, images=images)
    return {"key": it.key, "url": it.url, "title": it.title, "tier": it.tier, "score": it.score,
            "query": it.query, "duration_s": it.duration_s, **result}


def analyze(items: list[Item], out_path: Path, use_images: bool = True, workers: int = 6,
            tiers: tuple[str, ...] = ("hit", "baseline")) -> list[dict]:
    """Analyse hits and baselines (skip 'middle' to save cost). Cached by key in out_path."""
    done = {r["key"]: r for r in read_jsonl(out_path)}
    todo = [it for it in items if it.tier in tiers and it.key not in done]
    print(f"analysing {len(todo)} posts ({len(done)} cached)")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_analyze_one, it, use_images): it for it in todo}
        for i, f in enumerate(as_completed(futures), 1):
            it = futures[f]
            try:
                done[it.key] = f.result()
                print(f"  [{i}/{len(todo)}] {it.tier:8} {it.title[:60]}")
            except Exception as e:
                print(f"  [{i}/{len(todo)}] ! failed {it.url}: {e}")
            write_jsonl(out_path, done.values())  # save as we go so a crash loses nothing
    # keep tier/score current in case scoring was re-run
    tiers_now = {it.key: (it.tier, it.score) for it in items}
    for k, r in done.items():
        if k in tiers_now:
            r["tier"], r["score"] = tiers_now[k]
    write_jsonl(out_path, done.values())
    return list(done.values())
