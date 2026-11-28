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
import json
import os
from pathlib import Path
from typing import Protocol

from .log import say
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
                say(f"  ! judge batch failed: {r}")
            else:
                scores.extend(r)
        return scores


# ---------------------------------------------------------------- CXY's ad prompt judge (judge/)


class AdPromptJudge:
    """Adapter for the team's ad prompt judge in judge/ (rubric in judge/rubric.md).

    Their judge works on .txt files, so each batch writes p01.txt... plus the brief (including the
    brief read's banned obvious ideas) to <run>/prompt_judge/batch-N/ and calls `run_judge` unchanged.
    Its 0-100 weighted score becomes our 0-10 score. Hard-failed prompts and brief fit < 3 are left
    out (their gates), so they can't be shortlisted. If their judge errors, that batch falls back to
    RubricLLMPromptJudge so a hidden-brief run never dies here.
    """

    batch_size = 25  # one LLM call judges a whole batch (and spots near-duplicates within it)
    extra_guidance = ""  # set per run by the pipeline (brief read + team research) -> guidance.md
    coach_top = int(os.environ.get("NOSLOP_JUDGE_COACH_TOP", "0"))  # pipeline sets top_k when revising
    recalibrate: bool | None = None  # None = judge default (on); the re-judge of revisions turns it off
    stage = "prompt_judge"  # output folder + trace step prefix ("rejudge" for the second pass)
    # Gemini 2.5 Pro list price, for the spend ledger (their provider doesn't return usage)
    usd_per_in_tok, usd_per_out_tok = 1.25 / 1e6, 10.0 / 1e6

    async def judge(self, brief: Brief, candidates: list[PromptCandidate], tracer: Tracer) -> list[PromptScore]:
        import sys

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from judge import run_judge  # noqa: PLC0415 - repo-root package, imported lazily

        # gemini-2.5-pro now 404s for new API users ("no longer available"); use the current Pro unless .env says otherwise
        os.environ.setdefault("GEMINI_MODEL", "gemini-3.1-pro-preview")

        root = tracer.out_path.parent / self.stage
        step_prefix = "judge-prompts" if self.stage == "prompt_judge" else f"{self.stage}-prompts"
        batches = [candidates[i : i + self.batch_size] for i in range(0, len(candidates), self.batch_size)]

        async def one(i: int, batch: list[PromptCandidate]) -> list[PromptScore]:
            d = root / f"batch-{i + 1}"
            pdir = d / "prompts"
            pdir.mkdir(parents=True, exist_ok=True)
            for c in batch:
                (pdir / f"{c.id}.txt").write_text(c.prompt, encoding="utf-8")
            (d / "brief.md").write_text(brief.text, encoding="utf-8")
            with tracer.step(f"{step_prefix}-batch-{i + 1}", model="judge/ (see tool_calls)",
                             inputs={"judge": "AdPromptJudge", "ids": [c.id for c in batch], "dir": str(d)}) as st:
                try:
                    # guidance.md = the team's own JUDGE_GUIDANCE notes (if set) + this run's generated guidance
                    team = os.environ.get("JUDGE_GUIDANCE") or ""
                    if team and not Path(team).is_absolute():
                        team = str(REPO_ROOT / team)
                    texts = [Path(team).read_text(encoding="utf-8").strip()] if team and Path(team).is_file() else []
                    texts += [self.extra_guidance.strip()] if self.extra_guidance.strip() else []
                    guidance = None
                    if texts:
                        guidance = d / "guidance.md"
                        guidance.write_text("\n\n".join(texts) + "\n", encoding="utf-8")
                    # coaching (a full improvement plan for the top scorers) feeds the revise step; it costs one
                    # extra call, so it's only on when the pipeline asks for it (coach_top = top_k)
                    def call():
                        return asyncio.to_thread(run_judge, d / "brief.md", [str(pdir)], d / "out",
                                                 guidance_path=guidance, coach_top=self.coach_top,
                                                 recalibrate=self.recalibrate)
                    try:
                        res = await call()
                    except Exception as e:  # network drop / rate limit: wait, then one more go before falling back
                        if not llm.is_network_error(e):
                            raise
                        say(f"  ! ad judge hit a network error ({type(e).__name__}); retrying in 20 s")
                        await asyncio.sleep(20)
                        res = await call()
                except Exception as e:
                    st.output(error=f"{type(e).__name__}: {e}", fallback="RubricLLMPromptJudge")
                    say(f"  ! ad judge failed ({type(e).__name__}: {e}); falling back to rubric judge")
                    return await RubricLLMPromptJudge().judge(brief, batch, tracer)
                jt = json.loads((d / "out" / "judge_trace.json").read_text(encoding="utf-8"))
                in_chars = len(jt.get("system_prompt", "")) + len(jt.get("user_prompt", ""))
                out_chars = sum(len(a.get("raw_output") or "") for a in jt.get("attempts", []))
                est = len(jt.get("attempts", [])) * in_chars / 4 * self.usd_per_in_tok + out_chars / 4 * self.usd_per_out_tok
                # spend.jsonl tracks fal credit: only count it when the judge actually ran on fal
                usage = ({"cost": round(est, 4), "estimated": True} if jt.get("provider") == "fal"
                         else {"cost": 0.0, "billed_by": jt.get("provider"), "est_usd": round(est, 4)})
                st.tool_call(f"{jt.get('provider')}:{jt.get('model')}",
                             {"system_prompt": jt.get("system_prompt"), "user_prompt": jt.get("user_prompt")},
                             {"attempts": jt.get("attempts"), "usage": usage})
                out, excluded = [], {}
                for r in res["results"]:
                    pid = Path(r["file"]).stem
                    if r["disqualified"] or r["scores"]["brief_fit"] < 3:
                        excluded[pid] = r["hard_fails"] or [f"brief_fit {r['scores']['brief_fit']} < 3"]
                        continue
                    note = " ".join(
                        [f"+ {s}" for s in r["strengths"][:1]] + [f"- {f}" for f in r["failures"][:1]]
                        + ([f"Fix: {r['fix']}"] if r["fix"] else [])
                    )
                    out.append(PromptScore(prompt_id=pid, score=round(r["weighted"] / 10, 2),
                                           breakdown={**{k: float(v) for k, v in r["scores"].items()},
                                                      "weighted_100": float(r["weighted"])},
                                           notes=note,
                                           feedback={k: r.get(k) for k in ("score_reasons", "strengths", "failures",
                                                                           "fix", "coaching") if r.get(k)}))
                st.output(scored=len(out), excluded=excluded, top2=res["top2"],
                          slop_baseline=res["slop_baseline"], no_winner_reason=res["no_winner_reason"],
                          guidance_file=res.get("guidance_file"), guidance_applied=res.get("guidance_applied"),
                          weights=res.get("weights"), calibration=res.get("calibration"))
                return out

        results = await asyncio.gather(*(one(i, b) for i, b in enumerate(batches)))
        return [s for r in results for s in r]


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
