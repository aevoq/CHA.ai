"""Stage 3b: revise the shortlisted storyboards using the judge's feedback, keep a revision only if it wins.

The team judge (judge/) returns, for every prompt, a reason behind each criterion score, strengths,
failures and a fix; with coaching on it also gives the top scorers a full improvement plan
(what to keep, priority fixes with example rewrites, a beat plan, model risks + workarounds).
The writer model revises each shortlisted storyboard from that feedback, then originals and
revisions are judged together in ONE call (same scale, no recalibration), and each original is
replaced only if its revision scores higher after the critic's checks.
"""

from __future__ import annotations

import asyncio
import json

from . import critic, llm
from .log import say
from .prompts import candidate_from_item, item_from_candidate, writer_system
from .trace import Tracer
from .types import Brief, PromptCandidate, PromptScore

TIMEOUT_S = 210  # revising runs on the hidden-brief clock: give up and keep the originals after this

REVISE_TEMPLATE = """# Brief
{brief}

{brief_read_block}{product_block}# Your storyboard (as you wrote it)
{storyboard}

# The judge's feedback on it ({weighted}/100)
{feedback}

# Your task
Revise this storyboard to win back the points it lost. This is a REVISION, not a new idea: keep the concept, the
mode and the core of the twist, and keep everything the judge says works. Apply the priority fixes (use the example
rewrites where they fit), follow the beat plan if one is given, and route around every model risk with its
workaround. Every rule in your instructions still applies - the hook moves in the first second, the twist is SEEN in a
named shot, one camera move and one action per shot, word budget, no music in shots.

Return ONLY one JSON object in exactly the same format as the storyboard above (same keys, same number of shots)."""


def _feedback_text(fb: dict) -> str:
    lines: list[str] = []
    reasons = fb.get("score_reasons") or {}
    if reasons:
        lines.append("Why each score:")
        lines += [f"- {k}: {v}" for k, v in reasons.items() if v]
    if fb.get("strengths"):
        lines.append("Works:")
        lines += [f"- {s}" for s in fb["strengths"]]
    if fb.get("failures"):
        lines.append("Fails:")
        lines += [f"- {s}" for s in fb["failures"]]
    if fb.get("fix"):
        lines.append(f"Judge's fix: {fb['fix']}")
    co = fb.get("coaching") or {}
    if co:
        lines.append("")
        lines.append("Improvement plan:")
        if co.get("headline"):
            lines.append(f"Biggest lever: {co['headline']}")
        if co.get("keep"):
            lines.append("Keep: " + "; ".join(co["keep"]))
        for f in co.get("priority_fixes") or []:
            lines.append(f"- [{f.get('criterion', '?')}] problem: {f.get('problem', '')} | change: {f.get('change', '')}"
                         + (f" | e.g. {f['example_rewrite']}" if f.get("example_rewrite") else ""))
        if co.get("beat_plan"):
            lines.append("Beat plan: " + " / ".join(co["beat_plan"]))
        for m in co.get("model_risks") or []:
            lines.append(f"- model risk: {m.get('risk', '')} -> {m.get('workaround', '')}")
    return "\n".join(lines) or "(no detailed feedback)"


async def _revise_one(c: PromptCandidate, sc: PromptScore, brief: Brief, tracer: Tracer, *, brief_read_block: str,
                      product_block: str, model: str | None) -> PromptCandidate | None:
    user = REVISE_TEMPLATE.format(
        brief=brief.text, brief_read_block=brief_read_block, product_block=product_block,
        storyboard=json.dumps(item_from_candidate(c), indent=1, ensure_ascii=False),
        weighted=round(sc.breakdown.get("weighted_100", sc.score * 10)), feedback=_feedback_text(sc.feedback))
    with tracer.step(f"revise-{c.id}", model=model or llm.DEFAULT_MODEL, prompt=user,
                     inputs={"prompt_id": c.id, "coached": bool(sc.feedback.get("coaching"))}) as st:
        raw = await llm.complete_json(user, system=writer_system(), model=model, step=st, label="revise",
                                      max_tokens=8000)
        if isinstance(raw, list):
            raw = raw[0] if raw and isinstance(raw[0], dict) else {}
        rev = candidate_from_item(raw, len(c.shots) or 1, c.lens, c.mode) if isinstance(raw, dict) else None
        if rev is None:
            st.output(error="unusable revision")
            return None
        rev.id = f"{c.id}r"
        st.output(revised_id=rev.id, concept=rev.concept, prompt=rev.prompt)
        return rev


async def revise_shortlist(brief: Brief, top: list[PromptCandidate], scores: list[PromptScore], prompt_judge,
                           tracer: Tracer, *, brief_read_block: str = "", product_description: str = "",
                           model: str | None = None, rejudge: bool = False
                           ) -> tuple[list[PromptCandidate], list[PromptScore], dict]:
    """Returns (new shortlist, scores for everything judged incl. revisions, report)."""
    by_id = {s.prompt_id: s for s in scores}
    product_block = (f"# Product reference photo\nA real photo of the product is given to the video model. In the "
                     f"photo: {product_description}\n\n" if product_description else "")

    async def work():
        revs = await asyncio.gather(*(
            _revise_one(c, by_id[c.id], brief, tracer, brief_read_block=brief_read_block,
                        product_block=product_block, model=model) for c in top if c.id in by_id),
            return_exceptions=True)
        revs = [r for r in revs if isinstance(r, PromptCandidate)]
        if not revs:
            return [], []
        if not rejudge:
            # one round of revision, then build: no second judge call. Free safeguard: the rule-based critic -
            # a revision that breaks more rules than its original is dropped.
            out_scores = []
            for r in revs:
                o = next(c for c in top if c.id == r.id[:-1])
                if len(critic.check(r)) > len(critic.check(o)):
                    continue
                base = by_id[o.id]
                out_scores.append(PromptScore(prompt_id=r.id, score=base.score,
                                              breakdown={**base.breakdown, "revised_from": 0.0},
                                              notes=f"revision of {o.id} (not re-judged) | {base.notes}"))
            return [r for r in revs if any(s_.prompt_id == r.id for s_ in out_scores)], out_scores
        # judge originals and revisions side by side: same call, same scale; no coaching or recalibration
        overrides = {"coach_top": 0, "recalibrate": False, "stage": "rejudge"}
        saved = {k: getattr(prompt_judge, k) for k in overrides if hasattr(prompt_judge, k)}
        for k in saved:
            setattr(prompt_judge, k, overrides[k])
        try:
            pair = [c for c in top if c.id in {r.id[:-1] for r in revs}] + revs
            rescored = await prompt_judge.judge(brief, pair, tracer)
        finally:
            for k, v in saved.items():
                setattr(prompt_judge, k, v)
        rescored = critic.apply(pair, rescored, tracer)
        return revs, rescored

    try:
        revs, rescored = await asyncio.wait_for(work(), timeout=TIMEOUT_S)
    except Exception as e:  # incl. timeout: never block the run, keep the originals
        say(f"   revise skipped ({type(e).__name__}: {e}); keeping originals")
        with tracer.step("revise-select", inputs={"skipped": f"{type(e).__name__}: {e}"}):
            pass
        return top, scores, {"skipped": f"{type(e).__name__}: {e}"}

    new_by_id = {s.prompt_id: s for s in rescored}
    rev_by_orig = {r.id[:-1]: r for r in revs}
    out, report = [], {}
    rule = ("keep the revision only if it scores higher, same judge call" if rejudge else
            "one round: use the revision unless the rule-based critic finds more problems than in the original")
    with tracer.step("revise-select", inputs={"rule": rule}) as st:
        for c in top:
            r = rev_by_orig.get(c.id)
            o_sc, r_sc = new_by_id.get(c.id) or by_id.get(c.id), new_by_id.get(r.id) if r else None
            keep_rev = bool(r and r_sc and (not rejudge or o_sc is None or r_sc.score > o_sc.score))
            report[c.id] = {"original": o_sc.score if o_sc else None, "revision": r_sc.score if r_sc else None,
                            "revised_id": r.id if r else None, "kept": r.id if keep_rev else c.id}
            out.append(r if keep_rev else c)
        st.output(report=report)
    # the shortlist's scores now come from the side-by-side call; keep first-pass scores for everything else
    merged = [new_by_id.get(s.prompt_id, s) for s in scores] + [s for s in rescored if s.prompt_id.endswith("r")]
    return out, merged, report
