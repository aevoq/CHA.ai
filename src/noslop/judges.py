"""Judge interfaces + default implementations.

Teammates plug in their own judges with:
    --prompt-judge my_module:MyPromptJudge
    --video-judge  my_module:MyVideoJudge

A judge is any class with a no-arg constructor and an async `judge(...)` method
matching the Protocols below. Return one score per input; higher = better.
"""

from __future__ import annotations

import asyncio
import importlib
from pathlib import Path
from typing import Protocol

from . import llm
from .trace import Tracer
from .types import Brief, PromptCandidate, PromptScore, VideoResult, VideoScore

REPO_ROOT = Path(__file__).resolve().parents[2]


class PromptJudge(Protocol):
    async def judge(self, brief: Brief, candidates: list[PromptCandidate], tracer: Tracer) -> list[PromptScore]: ...


class VideoJudge(Protocol):
    async def judge(
        self,
        brief: Brief,
        videos: list[VideoResult],
        candidates: dict[str, PromptCandidate],
        prompt_scores: dict[str, PromptScore],
        tracer: Tracer,
    ) -> list[VideoScore]: ...


def load_plugin(spec: str):
    """'package.module:ClassName' -> instance."""
    mod_name, _, attr = spec.partition(":")
    if not attr:
        raise ValueError(f"judge spec must look like 'module:Class', got {spec!r}")
    return getattr(importlib.import_module(mod_name), attr)()


# ---------------------------------------------------------------- default prompt judge

PROMPT_JUDGE_SYSTEM = """You are a ruthless judge of short-form video concepts. You score text-to-video prompts
against a rubric before any money is spent rendering them. Be discriminating: use the full scale,
most prompts are average. Judge each prompt independently."""

PROMPT_JUDGE_TEMPLATE = """# Brief
{brief}

# Rubric
{rubric}

# Prompts to score
{prompts}

Return ONLY a JSON array, one object per prompt, with keys:
  "id": the prompt id,
  "scores": object mapping each rubric criterion name to a 1-10 score,
  "notes": one sentence of critique
"""


class RubricLLMPromptJudge:
    """Scores prompts with an LLM against rubrics/prompt_rubric.md (edit that file to change the rubric)."""

    rubric_path = REPO_ROOT / "rubrics" / "prompt_rubric.md"
    batch_size = 10

    async def judge(self, brief: Brief, candidates: list[PromptCandidate], tracer: Tracer) -> list[PromptScore]:
        rubric = self.rubric_path.read_text(encoding="utf-8")
        batches = [candidates[i : i + self.batch_size] for i in range(0, len(candidates), self.batch_size)]

        async def one(i: int, batch: list[PromptCandidate]) -> list[PromptScore]:
            listing = "\n\n".join(f"[{c.id}] concept: {c.concept}\nprompt: {c.prompt}" for c in batch)
            user = PROMPT_JUDGE_TEMPLATE.format(brief=brief.text, rubric=rubric, prompts=listing)
            with tracer.step(
                f"judge-prompts-batch-{i + 1}", model=llm.DEFAULT_MODEL, inputs={"ids": [c.id for c in batch]}, prompt=user
            ) as st:
                raw = await llm.complete_json(
                    user, system=PROMPT_JUDGE_SYSTEM, temperature=0.2, step=st, label="judge-prompts"
                )
                out = []
                for item in raw if isinstance(raw, list) else []:
                    scores = {k: float(v) for k, v in (item.get("scores") or {}).items() if isinstance(v, (int, float))}
                    if not scores:
                        continue
                    out.append(
                        PromptScore(
                            prompt_id=str(item.get("id")),
                            score=round(sum(scores.values()) / len(scores), 3),
                            breakdown=scores,
                            notes=str(item.get("notes", "")),
                        )
                    )
                st.output(scored=len(out))
                return out

        results = await asyncio.gather(*(one(i, b) for i, b in enumerate(batches)), return_exceptions=True)
        scores: list[PromptScore] = []
        for r in results:
            if isinstance(r, BaseException):
                print(f"  ! judge batch failed: {r}")
            else:
                scores.extend(r)
        return scores


# ---------------------------------------------------------------- default video judge


class PromptScoreVideoJudge:
    """Placeholder until the real video judge lands: ranks videos by their prompt's score.

    Ties between models on the same prompt are broken by --models order (earlier = preferred).
    """

    async def judge(self, brief, videos, candidates, prompt_scores, tracer) -> list[VideoScore]:
        with tracer.step("judge-videos", inputs={"judge": "prompt-score-passthrough", "n": len(videos)}) as st:
            out = [
                VideoScore(
                    video_id=v.id,
                    score=prompt_scores[v.prompt_id].score if v.prompt_id in prompt_scores else 0.0,
                    notes="placeholder: inherited prompt score",
                )
                for v in videos
                if v.ok
            ]
            st.output(scored=len(out))
            return out
