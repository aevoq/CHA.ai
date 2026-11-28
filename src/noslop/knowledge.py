"""The team's taste knowledge base (taste_miner/out, built by akxro's taste_miner).

taste_miner contrasted over-performing short promo videos with weaker peers and wrote:
- craft_guide.md      -> principles, hook patterns and an avoid list: goes into the prompt writer's system prompt
- format_library.json -> researched ad formats: each generation batch is built around one (replaces our old lenses)
- critic_rubric.md    -> checks that separate hits from misses: added to what the prompt judge reads

Formats whose build needs code-driven typography/UI animation or music-synced type are skipped, because
this pipeline renders video-model shots + a voice-over + an end card. They come back automatically if
their `ai_build` text changes or we add motion graphics.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
KB_DIR = Path(os.environ.get("NOSLOP_KB_DIR", REPO_ROOT / "taste_miner" / "out"))

NOT_BUILDABLE = re.compile(
    r"built entirely in code|kinetic type in code|ui mock-ups rendered in code|word timings drive", re.I)

PIPELINE_LIMITS = (
    "Our pipeline renders 3 generated video shots, then adds a voice-over and ONE end card (brand + tagline) in "
    "editing. It cannot add captions, kinetic typography, UI mock-ups or text overlays during the shots, and shots "
    "contain no music (a score may be added over the whole ad later - describe it in music_brief). Where the guide "
    "says captions, title cards or a score, carry that idea with pictures, sound effects and the voice-over instead."
)


def load_formats() -> list[dict]:
    f = KB_DIR / "format_library.json"
    if not f.is_file():
        return []
    try:
        formats = json.loads(f.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    return [x for x in formats if x.get("name") and not NOT_BUILDABLE.search(x.get("ai_build", ""))]


def format_lens(fmt: dict) -> str:
    """One format as the batch's creative brief. Starts with 'name:' so traces/logs can show the name."""
    parts = [f"{fmt['name']}: {fmt.get('description', '')}"]
    for key, label in (("steal_this", "Steal this"), ("fits_briefs_like", "Fits briefs like"),
                       ("visual_recipe", "Look"), ("audio_recipe", "Sound")):
        if fmt.get(key):
            parts.append(f"{label}: {fmt[key]}")
    return "\n  ".join(parts)


def craft_guide() -> str:
    """craft_guide.md without its format-library section (formats are handed out one per batch instead)."""
    f = KB_DIR / "craft_guide.md"
    if not f.is_file():
        return ""
    text = f.read_text(encoding="utf-8")
    return re.sub(r"\n## Format library.*?(?=\n## )", "\n", text, flags=re.S).strip()


def critic_checks() -> str:
    """critic_rubric.md as plain checks (the pairwise A/B instructions don't apply to our scored judge)."""
    f = KB_DIR / "critic_rubric.md"
    if not f.is_file():
        return ""
    lines = [ln for ln in f.read_text(encoding="utf-8").splitlines()
             if ln.startswith("- ") or ln.startswith("#")]
    body = "\n".join(ln for ln in lines if not ln.startswith("#"))
    return ("# Team research: checks that separate over-performing videos from weak ones (weights in brackets)\n"
            + body) if body else ""
