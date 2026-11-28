"""brief -> N prompts -> prompt judge -> top-k -> videos on M models -> video judge -> final.mp4 + traces.json"""

from __future__ import annotations

import asyncio
import json
import random
import shutil
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .log import say
from . import llm
from . import critic, knowledge
from .revise import revise_shortlist
from .brief_read import as_block, judge_guidance, read_brief
from .finish import finish
from .judges import PromptJudge, VideoJudge
from .product_image import find_logo, find_product_ref
from .prompts import generate_prompts, load_concept_history, load_insights, save_concept_history
from .trace import Tracer
from .types import Brief, PromptCandidate, PromptScore
from .video import VideoModel, estimate_cost, render_all

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class RunConfig:
    n_prompts: int = 12
    top_k: int = 1
    shots: int = 3  # shots per storyboard (~5 s each)
    max_per_lens: int = 3
    batch_timeout_s: float = 180.0  # stop waiting for slow prompt batches after this
    models: list[VideoModel] = field(default_factory=list)
    skip_video: bool = False
    quality: str = "draft"
    budget: float = 15.0  # hard cap on estimated video spend per run, USD
    concurrency: int = 8
    seed: int | None = None
    llm_model: str | None = None
    writer_model: str | None = None  # storyboard writer (default: llm_model); a faster model shortens step 2
    use_product_ref: bool = True
    product_image: Path | None = None  # override the scraped photo
    refresh_product: bool = False
    use_history: bool = True
    voiceover: bool = True
    end_card: bool = True
    multishot: bool = True  # models with native multi-shot (Kling) render the storyboard in one call
    chain_shots: bool = False  # True: render shots one after another, each from the previous shot (slower)
    recalibrate: bool = False  # judge's median re-check: shifts scores, rarely the ranking; ~1.5-2 min
    human_mix: bool = False  # with -k 2+: one video with people and one with no people at all
    finish_all: bool = True  # finish every rendered video (final.mp4, final_2.mp4, ...), not just the winner
    rejudge: bool = False  # re-judge revisions against originals (one more judge call, ~1 min)
    coach: bool = False  # judge's extra improvement-plan call for revise (+~1 min); reasons/failures/fix are always used
    revise: bool = True  # revise the shortlist from the judge's feedback (+~3 min, ~$0.50)
    music: str | None = "elevenlabs"  # music model (noslop.music.MODELS) or None
    music_file: Path | None = None  # use this track instead of generating one
    vocals: str = "auto"  # sung jingle: auto (music direction decides) | on | off
    from_run: Path | None = None  # reuse prompts/scores from an earlier run dir
    prompt_ids: list[str] = field(default_factory=list)  # with from_run: render exactly these
    insights_dir: Path = REPO_ROOT / "insights"
    extra_insights: list[Path] = field(default_factory=list)
    outputs_dir: Path = REPO_ROOT / "outputs"


def _rel(p: Path) -> str:
    """Repo-relative path for traces (as the submission expects), absolute if outside the repo."""
    try:
        return str(p.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def _llm_cost(tracer: Tracer) -> float:
    return _llm_cost_steps(tracer.doc["steps"])


def _llm_cost_steps(steps: list[dict]) -> float:
    total = 0.0
    for s in steps:
        for tc in s.get("tool_calls", []):
            usage = (tc.get("result") or {}).get("usage") or {}
            if isinstance(usage, dict) and isinstance(usage.get("cost"), (int, float)):
                total += usage["cost"]
    return total


def _record_spend(outputs_dir: Path, run_id: str, slug: str, tracer: Tracer, video_usd: float) -> None:
    """Append to outputs/spend.jsonl so the team can see total fal spend across runs."""
    llm_usd = _llm_cost(tracer)
    row = {"run_id": run_id, "brief": slug, "llm_usd": round(llm_usd, 4), "video_usd_est": round(video_usd, 2)}
    _append_spend(outputs_dir, row)
    tracer.doc["spend"] = row
    tracer.flush()
    say(f"   spend this run: llm ${llm_usd:.2f} + video ${video_usd:.2f}; total so far ${total_spent(outputs_dir):.2f}")


def _append_spend(outputs_dir: Path, row: dict) -> None:
    with (outputs_dir / "spend.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def total_spent(outputs_dir: Path) -> float:
    f = outputs_dir / "spend.jsonl"
    if not f.is_file():
        return 0.0
    rows = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    return sum(r.get("llm_usd", 0) + r.get("video_usd_est", 0) for r in rows)


def _dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.model_dump()), encoding="utf-8")


def shortlist(
    candidates: list[PromptCandidate], scores: list[PromptScore], top_k: int, max_per_lens: int,
    mode_margin: float = 1.5,
) -> list[PromptCandidate]:
    """Top-k by score, kept diverse: first the best storyboard of each ad mode (if it is within `mode_margin` of
    the overall best), then by score with at most `max_per_lens` per format. The top storyboard is always first."""
    by_id = {s.prompt_id: s for s in scores}
    # ties (common once critic penalties are applied) go to the judge's own score
    ranked = sorted((c for c in candidates if c.id in by_id), reverse=True,
                    key=lambda c: (by_id[c.id].score, by_id[c.id].breakdown.get("weighted_100", 0.0)))
    picked, per_lens = [], Counter()
    if ranked and top_k > 1:
        best = by_id[ranked[0].id].score
        seen_modes = set()
        for c in ranked:
            if c.mode and c.mode not in seen_modes and by_id[c.id].score >= best - mode_margin and len(picked) < top_k:
                seen_modes.add(c.mode)
                picked.append(c)
                per_lens[c.lens] += 1
        if len(picked) >= top_k:
            return picked
    for c in ranked:
        if c in picked:
            continue
        if per_lens[c.lens] < max_per_lens:
            picked.append(c)
            per_lens[c.lens] += 1
        if len(picked) == top_k:
            return picked
    for c in ranked:  # cap left us short: backfill by score
        if c not in picked:
            picked.append(c)
        if len(picked) == top_k:
            break
    return picked


def human_mix(candidates: list[PromptCandidate], scores: list[PromptScore], top: list[PromptCandidate],
              k: int) -> list[PromptCandidate]:
    """Make sure the k videos include the best storyboard WITH people and the best with NO people at all."""
    by_id = {s.prompt_id: s for s in scores}
    ranked = sorted((c for c in candidates if c.id in by_id), key=lambda c: -by_id[c.id].score)
    with_p = next((c for c in ranked if critic.has_humans(c)), None)
    without = next((c for c in ranked if not critic.has_humans(c)), None)
    picks = [c for c in (with_p, without) if c is not None]
    if without is None:
        say("  ! --human-mix: no storyboard is free of people; using the normal shortlist")
    rest = [c for c in top + ranked if c not in picks]
    return (picks + rest)[:k]


async def run(brief: Brief, cfg: RunConfig, prompt_judge: PromptJudge, video_judge: VideoJudge) -> Path | None:
    seed = cfg.seed if cfg.seed is not None else random.randrange(2**31)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    brief_dir = cfg.outputs_dir / brief.slug
    run_dir = brief_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    tracer = Tracer(brief.path, run_dir / "traces.json")
    tracer.doc["config"] = {
        "run_id": run_id,
        "seed": seed,
        "n_prompts": cfg.n_prompts,
        "top_k": cfg.top_k,
        "shots_per_ad": cfg.shots,
        "max_per_lens": cfg.max_per_lens,
        "video_models": [m.endpoint for m in cfg.models],
        "quality": cfg.quality,
        "budget_usd": cfg.budget,
        "llm_model": cfg.llm_model or llm.DEFAULT_MODEL,
        "writer_model": cfg.writer_model or cfg.llm_model or llm.DEFAULT_MODEL,
        "prompt_judge": type(prompt_judge).__name__,
        "video_judge": type(video_judge).__name__,
    }
    tracer.flush()
    say(f"run {run_id}  seed={seed}  -> {run_dir}")

    # 0. product reference photo from the brief's URL (optional; falls back to text-to-video)
    # runs alongside the brief read (step 1b) - on a new brief both are uncached and take a minute or two
    ref_task = asyncio.create_task(find_product_ref(brief, brief_dir / "product", tracer, refresh=cfg.refresh_product,
                                                    override=cfg.product_image)) if cfg.use_product_ref else None
    ref = None
    ref_done = ref_task is None

    async def product_ref():
        nonlocal ref, ref_done
        if not ref_done:
            ref, ref_done = await ref_task, True
            tracer.doc["config"]["product_reference"] = (ref.source_url or None) if ref else None
            tracer.doc["config"]["logo_reference"] = (ref.logo_source_url or None) if ref else None
            say(f"0. product reference: {(ref.source_url or 'none') if ref else 'none (text-to-video)'}"
                + (f"; logo reference: {ref.logo_source_url}" if ref and ref.logo_source_url else ""))
        return ref

    br_block = ""
    if cfg.from_run:
        cached_br = brief_dir / "brief_read.json"
        if cached_br.is_file():
            from .brief_read import BriefRead
            br_block = as_block(BriefRead.model_validate_json(cached_br.read_text(encoding="utf-8")))
        # 1-3 replaced: reuse an earlier run's prompts + scores (no LLM spend)
        src = cfg.from_run
        with tracer.step("reuse-prompts", inputs={"from_run": _rel(src), "prompt_ids": cfg.prompt_ids}) as st:
            candidates = [PromptCandidate(**c) for c in json.loads((src / "prompts.json").read_text(encoding="utf-8"))]
            scores = [PromptScore(**s) for s in json.loads((src / "prompt_scores.json").read_text(encoding="utf-8"))]
            if cfg.prompt_ids:
                by_id = {c.id: c for c in candidates}
                missing = [i for i in cfg.prompt_ids if i not in by_id]
                if missing:
                    raise RuntimeError(f"prompt ids {missing} not in {src / 'prompts.json'}")
                top = [by_id[i] for i in cfg.prompt_ids]
            else:
                top = [PromptCandidate(**c) for c in json.loads((src / "shortlist.json").read_text(encoding="utf-8"))]
            score_by_id = {s.prompt_id: s for s in scores}
            st.output(selected=[c.id for c in top])
        for name in ("prompts.json", "prompt_scores.json"):
            shutil.copyfile(src / name, run_dir / name)
        _dump(run_dir / "shortlist.json", top)
        say(f"1-3. reusing prompts from {_rel(src)}:")
    else:
        # 1. research insights from the scraper (optional)
        with tracer.step("load-insights", inputs={"dir": str(cfg.insights_dir), "extra": [str(p) for p in cfg.extra_insights]}) as st:
            insights = load_insights(brief, cfg.insights_dir, cfg.extra_insights)
            st.output(chars=len(insights), insights=insights)
        say(f"1. insights: {len(insights)} chars")

        # 1b. brief read: what the product does + the obvious ideas to ban (cached per brief)
        br = await read_brief(brief, brief_dir / "brief_read.json", tracer,
                              refresh=cfg.refresh_product, model=cfg.llm_model)
        await product_ref()  # generation needs the product description
        br_block = as_block(br) if br else ""
        say(f"1b. brief read: {len(br.obvious_ideas) if br else 0} obvious ideas banned")

        # 2. generate prompts
        history = load_concept_history(brief_dir) if cfg.use_history else []
        candidates = await generate_prompts(
            brief, tracer, n=cfg.n_prompts, insights=insights, rng=random.Random(seed),
            model=cfg.writer_model or cfg.llm_model,
            product_description=ref.description if ref else "", avoid_concepts=history, brief_read_block=br_block,
            shots=cfg.shots, batch_timeout_s=cfg.batch_timeout_s, no_humans_object=cfg.human_mix,
        )
        _dump(run_dir / "prompts.json", candidates)
        say(f"2. generated {len(candidates)} prompts (avoiding {len(history)} earlier concepts)")

        # 3. judge prompts + shortlist
        checks = knowledge.critic_checks()
        modes_g = knowledge.mode_judge_guidance()
        if hasattr(prompt_judge, "extra_guidance"):
            # the team judge takes a guidance file: brief read + research go there; it sees the brief as written
            prompt_judge.extra_guidance = judge_guidance(br, checks, modes_g)
            judge_brief = brief
        else:  # other judges: append the same context to the brief text
            judge_brief = brief.model_copy(update={"text": brief.text + ("\n\n" + br_block if br_block else "")
                                                   + ("\n\n" + checks if checks else "")
                                                   + ("\n\n" + modes_g if modes_g else "")})
        if hasattr(prompt_judge, "recalibrate"):
            prompt_judge.recalibrate = cfg.recalibrate
        if cfg.revise and hasattr(prompt_judge, "coach_top"):
            # the judge's improvement plans feed the revise step; +2 because our shortlist is mode-diverse,
            # so it can pick a storyboard just below the judge's own top k
            prompt_judge.coach_top = (cfg.top_k + 2) if cfg.coach else 0
        scores = await prompt_judge.judge(judge_brief, candidates, tracer)
        if not scores and candidates:
            # every judge failed (e.g. the network dropped): don't lose the run - rank by the free critic alone
            say("  ! no judge scores; ranking by the rule-based critic only")
            with tracer.step("judge-fallback-critic-only", inputs={"reason": "no judge scores"}):
                scores = [PromptScore(prompt_id=c.id, score=7.0, notes="critic-only fallback") for c in candidates]
        scores = critic.apply(candidates, scores, tracer)  # free research checks, penalise rule breaks
        _dump(run_dir / "prompt_scores.json", scores)
        with tracer.step("shortlist", inputs={"top_k": cfg.top_k, "max_per_lens": cfg.max_per_lens}) as st:
            top = shortlist(candidates, scores, cfg.top_k, cfg.max_per_lens)
            if cfg.human_mix and cfg.top_k >= 2:
                top = human_mix(candidates, scores, top, cfg.top_k)
            score_by_id = {s.prompt_id: s for s in scores}
            st.output(shortlist=[{"id": c.id, "score": score_by_id[c.id].score, "mode": c.mode, "lens": c.lens, "concept": c.concept} for c in top])
        say(f"3. judged {len(scores)}; shortlisted {len(top)}:")
        if cfg.revise and top:
            # 3b. revise the shortlist from the judge's feedback; keep a revision only if it beats its original
            for c in top:
                say(f"   {c.id} {score_by_id[c.id].score:5.2f}  {('[' + c.mode + '] ') if c.mode else ''}{c.concept[:90]}")
            first_ids = [c.id for c in top]
            top, scores, rev_report = await revise_shortlist(
                judge_brief, top, scores, prompt_judge, tracer, brief_read_block=br_block,
                product_description=ref.description if ref else "", model=cfg.llm_model, rejudge=cfg.rejudge)
            score_by_id = {s.prompt_id: s for s in scores}
            _dump(run_dir / "prompt_scores.json", scores)
            (run_dir / "revisions.json").write_text(json.dumps(rev_report, indent=2), encoding="utf-8")
            kept = sum(1 for c in top if c.id not in first_ids)
            say(f"3b. revised from judge feedback: {kept}/{len(top)} revisions used"
                + ("" if "skipped" not in rev_report else f" (skipped: {rev_report['skipped']})") + ":")
        _dump(run_dir / "shortlist.json", top)
        save_concept_history(brief_dir, run_id, top)
    for c in top:
        sc = score_by_id.get(c.id)
        say(f"   {c.id} {sc.score if sc else 0:5.2f}  {('[' + c.mode + '] ') if c.mode else ''}{c.concept[:90]}")

    await product_ref()
    # 4. cost gate, then render
    est = estimate_cost(top, cfg.models, cfg.quality)
    per_model = ", ".join(f"{m.key}@{m.tiers[cfg.quality]} ${sum(m.cost(c, cfg.quality) for c in top):.2f}" for m in cfg.models)
    say(f"4. render plan: {len(top)} prompts x {len(cfg.models)} models = {len(top) * len(cfg.models)} videos, "
          f"est ${est:.2f} ({per_model}); budget ${cfg.budget:.2f}; spent so far ${total_spent(cfg.outputs_dir):.2f}")
    with tracer.step("cost-gate", inputs={"quality": cfg.quality, "budget_usd": cfg.budget}) as st:
        st.output(estimated_video_usd=round(est, 2), allowed=est <= cfg.budget and not cfg.skip_video)
    if cfg.skip_video or est > cfg.budget:
        tracer.finish(None)
        _record_spend(cfg.outputs_dir, run_id, brief.slug, tracer, 0.0)
        if cfg.skip_video:
            say("--skip-video: stopping before rendering")
            return None
        raise RuntimeError(f"estimated ${est:.2f} exceeds --budget ${cfg.budget:.2f}; lower -k / -m or raise --budget")

    videos = await render_all(
        top, cfg.models, run_dir / "videos", tracer, quality=cfg.quality,
        ref_url=(ref.fal_url or None) if ref else None, concurrency=cfg.concurrency,
        logo_url=(ref.logo_fal_url or None) if ref else None, chain=cfg.chain_shots,
        multishot=cfg.multishot,
    )
    # only successful renders are billed; record before anything else can fail
    cand_by_id = {c.id: c for c in top}
    model_by_key = {m.key: m for m in cfg.models}
    billed = sum(model_by_key[v.model_key].cost(cand_by_id[v.prompt_id], cfg.quality) for v in videos if v.ok)
    _record_spend(cfg.outputs_dir, run_id, brief.slug, tracer, billed)
    _dump(run_dir / "videos.json", videos)
    ok = [v for v in videos if v.ok]
    if not ok:
        tracer.finish(None)
        raise RuntimeError("nothing was shortlisted (no storyboards were scored) - see traces.json" if not top
                           else "every render failed - see traces.json")

    # 5. judge videos + pick final
    vscores = await video_judge.judge(brief, ok, {c.id: c for c in top}, score_by_id, tracer)
    _dump(run_dir / "video_scores.json", vscores)
    model_rank = {m.key: i for i, m in enumerate(cfg.models)}
    by_id = {v.id: v for v in ok}
    best = max(
        (s for s in vscores if s.video_id in by_id),
        key=lambda s: (s.score, -model_rank.get(by_id[s.video_id].model_key, 99)),
    )
    winner = by_id[best.video_id]
    with tracer.step("select-final", inputs={"video_id": winner.id, "score": best.score}) as st:
        st.output(prompt=next(c.prompt for c in top if c.id == winner.prompt_id))
    say(f"5. winner {winner.id} (score {best.score:.2f})")

    # 6. finish: music, voice-over / jingle and end card (falls back to the raw clip on any failure).
    # --finish-all finishes every rendered video (hidden briefs can ask for several per brief), best first.
    ranked = sorted((s_ for s_ in vscores if s_.video_id in by_id),
                    key=lambda s_: (-s_.score, model_rank.get(by_id[s_.video_id].model_key, 99)))
    to_finish = [by_id[s_.video_id] for s_ in ranked] if cfg.finish_all else [winner]
    n_steps = len(tracer.doc["steps"])

    async def finish_one(i: int, v) -> Path:
        tag = "" if i == 0 else f"_{i + 1}"
        raw_i, final_i = run_dir / f"final{tag}_raw.mp4", run_dir / f"final{tag}.mp4"
        shutil.copyfile(v.local_path, raw_i)
        if not (cfg.voiceover or cfg.end_card):
            shutil.copyfile(raw_i, final_i)
            return final_i
        made = await finish(brief, next(c for c in top if c.id == v.prompt_id), raw_i, final_i, tracer,
                            voiceover=cfg.voiceover, end_card=cfg.end_card, context=br_block,
                            music=cfg.music, music_file=cfg.music_file, vocals=cfg.vocals,
                            logo=find_logo(brief_dir / "product") if cfg.use_product_ref else None)
        if made == raw_i:
            shutil.copyfile(raw_i, final_i)
        return final_i

    finals = await asyncio.gather(*(finish_one(i, v) for i, v in enumerate(to_finish)))
    raw, final = run_dir / "final_raw.mp4", finals[0]
    if cfg.voiceover or cfg.end_card:
        finish_usd = _llm_cost_steps(tracer.doc["steps"][n_steps:])
        _append_spend(cfg.outputs_dir, {"run_id": run_id, "brief": brief.slug, "stage": "finish",
                                        "llm_usd": round(finish_usd, 4), "video_usd_est": 0.0})
        sp = tracer.doc.get("spend") or {}
        sp["finish_usd"] = round(finish_usd, 4)  # music, voice-over and the finishing vision calls
        sp["total_usd"] = round(sp.get("llm_usd", 0) + sp.get("video_usd_est", 0) + finish_usd, 4)
        tracer.doc["spend"] = sp

    # promote to the canonical submission location outputs/<slug>/{final.mp4, final_2.mp4, ..., traces.json}
    for old in brief_dir.glob("final_*.mp4"):
        old.unlink()
    canonical = brief_dir / "final.mp4"
    shutil.copyfile(final, canonical)
    extra = []
    for i, f in enumerate(finals[1:], start=2):
        shutil.copyfile(f, brief_dir / f"final_{i}.mp4")
        extra.append(_rel(brief_dir / f"final_{i}.mp4"))
    tracer.doc["output_videos"] = [_rel(canonical)] + extra
    tracer.doc["output_video_prompts"] = [v.prompt_id for v in to_finish]
    if extra:
        say(f"   also finished: {', '.join(extra)}")
    tracer.finish(_rel(canonical))
    shutil.copyfile(run_dir / "traces.json", brief_dir / "traces.json")
    say(f"   final -> {canonical}  (raw clip: {_rel(raw)}); total spend so far ${total_spent(cfg.outputs_dir):.2f}")
    return canonical
