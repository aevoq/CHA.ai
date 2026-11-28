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


# ---- ad modes (taste_miner/out/ad_mode.md): comedy / hero problem-solver / object only ----------------------------

# what the generator should state for each mode, in the storyboard's "mode_plan" (the judge reads the key ones)
MODE_KEY_FIELDS = {
    "comedy": ("comic_engine", "premise", "true_benefit_being_joked_about", "turn", "product_role", "button"),
    "hero_problem_solver": ("stakeholder", "problem", "product_moment", "after_state", "proof_detail"),
    "object_only": ("hero_object", "signature_feature", "object_approach", "transformation_or_reveal"),
}

# our pipeline can't do some things ad_mode.md asks for; said once, next to the mode
MODE_PIPELINE_NOTES = (
    "Pipeline notes for this mode: on-screen text exists only on the final end card (leave text_supers empty and "
    "carry jokes/lines with pictures, sound effects and the voice-over); shots have no music, so 'sound' means "
    "the product's own sounds, sound effects and ambience; a short spoken line in the native audio is fine, but "
    "nothing may depend on lip-synced dialogue. The voice-over is ONE line of at most 12 words, added in editing "
    "after the hook: if the idea needs words, write that line in mode_plan as \"voiceover_line\"."
)


def _section(text: str, heading_re: str) -> str:
    m = re.search(rf"^## {heading_re}.*?(?=^## |\Z)", text, flags=re.S | re.M)
    return m.group(0).strip().rstrip("-").strip() if m else ""


def load_modes() -> list[dict]:
    """The three ad modes, each {key, title, text, formats}. `text` is the mode's section of ad_mode.md
    (what it is, fits when, engines, fill-in template, checks, A-vs-B questions). Empty if the file is missing."""
    f = KB_DIR / "ad_mode.md"
    if not f.is_file():
        return []
    text = f.read_text(encoding="utf-8")
    modes = []
    for sec in re.findall(r"^## Mode \d+:.*?(?=^## |\Z)", text, flags=re.S | re.M):
        title = sec.splitlines()[0].split(":", 1)[1].strip()
        key = (re.search(r'"mode":\s*"([^"]+)"', sec) or [None, title.lower().replace(" ", "_")])[1]
        fmt_hint = re.search(r'"format_from_library":\s*"e\.g\.\s*([^"]+)"', sec)
        formats = [s.strip() for s in fmt_hint.group(1).split("/")] if fmt_hint else []
        modes.append({"key": key, "title": title, "text": sec.strip().rstrip("-").strip(), "formats": formats})
    return modes


def mode_shared_checks() -> str:
    f = KB_DIR / "ad_mode.md"
    return _section(f.read_text(encoding="utf-8"), r"Shared checks") if f.is_file() else ""


def mode_judge_guidance() -> str:
    """Shared checks + each mode's checks and A-vs-B questions, adapted to our pipeline, for the judge."""
    modes = load_modes()
    if not modes:
        return ""
    shared = mode_shared_checks()
    # S9/S8 in the doc assume a music bed and no native speech; restate them for our pipeline
    shared = re.sub(r"\| Silent, or music that ignores the cuts \|",
                    "| Silent, or sound effects/ambience that don't relate to what's on screen (shots have no music "
                    "by design; a voice-over is added in finishing) |", shared)
    shared = re.sub(r"\| Needs lip-synced dialogue, ",
                    "| Depends on lip-synced dialogue (a short spoken line in native audio is fine), ", shared)
    parts = ["## Ad modes (team research: taste_miner/out/ad_mode.md)",
             "Every candidate states its mode on a 'Mode:' line. Apply the shared checks to all candidates and the "
             "mode's own checks to candidates of that mode. A failed check lowers the most relevant dimension "
             "(e.g. S3/C1/H3 -> brief_fit, S1/S2 -> ad_strength, S8 -> feasibility); it is not a hard fail unless "
             "the rubric already says so. Use the mode's A-vs-B questions to separate close candidates.",
             "", shared.replace("## Shared checks", "### Shared checks")]
    for m in modes:
        checks = re.search(r"\*\*Mode checks:\*\*(.*?)(?=\*\*Judge|\Z)", m["text"], flags=re.S)
        avb = re.search(r"\*\*Judge, A vs B:\*\*(.*)", m["text"], flags=re.S)
        parts += ["", f"### Mode: {m['title']} ({m['key']})"]
        if checks:
            parts.append(checks.group(1).strip())
        if avb:
            parts += ["A vs B:", avb.group(1).strip()]
    return "\n".join(parts)


# ---- meme library (taste_miner/out/meme_library.json, built by taste_miner/meme_miner.py) --------------------------
# Brand-safe meme FORMATS found with Gemini + Google Search. Only comedy batches get them: a few per batch, so
# different batches lean on different jokes. Missing file -> nothing changes.


def load_memes() -> list[dict]:
    f = KB_DIR / "meme_library.json"
    if not f.is_file():
        return []
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    return [m for m in data.get("formats", []) if isinstance(m, dict) and m.get("name") and m.get("mechanic")]


def meme_block(rng, k: int | None = None) -> tuple[str, list[str]]:
    """A few meme formats as inspiration for a comedy batch. Returns (text, names); ("", []) if there's no library.
    NOSLOP_MEMES_PER_BATCH sets how many (default 3; 0 turns memes off)."""
    k = int(os.environ.get("NOSLOP_MEMES_PER_BATCH", "3")) if k is None else k
    memes = load_memes()
    if not memes or k <= 0:
        return "", []
    picks = rng.sample(memes, k=min(k, len(memes)))
    lines = ["Meme formats you MAY build the joke on (team research, brand-safe; optional - use at most one, only "
             "if it fits the product's real benefit). Use the mechanic, never the meme itself: no original images, "
             "footage, sounds, catchphrases tied to real people, or real people. Rebuild it with original characters "
             "and make the product cause or resolve the joke. Keep it kind: no insults, no punching down."]
    for m in picks:
        beats = " -> ".join(m.get("structure_beats") or [])
        lines.append(f"- {m['name']} ({m.get('comic_engine', '')}): {m['mechanic']}"
                     + (f" Beats: {beats}." if beats else "")
                     + (f" Build: {m['video_build']}" if m.get("video_build") else "")
                     + (f" Avoid: {m['avoid']}" if m.get("avoid") else ""))
    return "\n".join(lines) + "\n", [m["name"] for m in picks]
