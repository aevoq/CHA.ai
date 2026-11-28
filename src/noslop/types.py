"""Shared data types passed between pipeline stages.

These are the contract between the harness and the pluggable parts
(prompt judge, video judge, scraper insights). Keep them stable.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field


class Brief(BaseModel):
    slug: str  # e.g. "01-ep-133", derived from the file name
    path: str
    title: str
    text: str  # full markdown of the brief


class PromptCandidate(BaseModel):
    id: str  # e.g. "p07"
    lens: str  # the creative angle this prompt was generated under
    concept: str  # one-line idea, human readable
    prompt: str  # the actual text-to-video prompt (assembled from `scene`)
    scene: dict[str, str] = {}  # single-shot spec fields (legacy single-shot candidates)
    # multi-shot storyboard: [{"n", "purpose", "transition": "first"|"cut"|"continue", "duration_s", "scene", "prompt"}]
    # `prompt` above is then the whole storyboard as a timed shot list (what the judge reads)
    shots: list[dict] = []
    twist: str = ""  # the one retellable twist (craft guide)
    mode: str = ""  # ad mode (taste_miner/out/ad_mode.md): comedy | hero_problem_solver | object_only
    mode_plan: dict = {}  # the mode's fill-in template, as the generator filled it
    music_brief: str = ""  # desired score under the whole ad (not rendered yet)
    duration_s: int = Field(ge=3, le=30)
    aspect_ratio: str = "16:9"
    rationale: str = ""  # why this should engage the viewer


class PromptScore(BaseModel):
    prompt_id: str
    score: float  # higher is better; scale is up to the judge
    breakdown: dict[str, float] = {}
    # judge feedback the reviser can act on: score_reasons, strengths, failures, fix, coaching (improvement plan)
    feedback: dict = {}
    notes: str = ""


class VideoResult(BaseModel):
    id: str  # e.g. "p07__kling-v4"
    prompt_id: str
    model_key: str
    endpoint: str
    arguments: dict
    ok: bool
    video_url: str | None = None
    local_path: str | None = None
    error: str | None = None
    duration_ms: int = 0
    shots: list[dict] = []  # per-shot renders for storyboards: endpoint, arguments, local_path, video_url


class VideoScore(BaseModel):
    video_id: str
    score: float
    breakdown: dict[str, float] = {}
    notes: str = ""


def load_brief(path: str | Path) -> Brief:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    title = next(
        (line.lstrip("# ").strip() for line in text.splitlines() if line.startswith("#")),
        p.stem,
    )
    return Brief(slug=p.stem, path=str(p), title=title, text=text)
