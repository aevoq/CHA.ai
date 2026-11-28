from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv


def main() -> None:
    load_dotenv()
    # imports after load_dotenv so NOSLOP_LLM_MODEL from .env is honoured
    from . import video
    from .judges import AdPromptJudge, PromptScoreVideoJudge, load_plugin
    from .log import say, set_tag
    from .pipeline import RunConfig, run
    from .types import load_brief

    ap = argparse.ArgumentParser(prog="noslop", description="brief -> prompts -> judge -> videos -> final.mp4 + traces.json")
    ap.add_argument("briefs", nargs="+", type=Path, help="one or more brief .md files")
    ap.add_argument("-n", "--n-prompts", type=int, default=12, help="storyboards to write (default 12: 4 per ad mode)")
    ap.add_argument("-k", "--top-k", type=int, default=1,
                    help="videos to make: the top k storyboards are rendered and all finished (default 1)")
    ap.add_argument("--shots", type=int, default=3, help="shots per ad, ~5 s each (default 3 = ~15 s; 1 = single shot)")
    ap.add_argument("--max-per-lens", type=int, default=3, help="diversity cap on the shortlist")
    ap.add_argument("--batch-timeout", type=float, default=180.0,
                    help="seconds to wait for storyboard batches before dropping the slow ones (default 180)")
    ap.add_argument("--sequential", action="store_true", help="run several briefs one after another, not in parallel")
    ap.add_argument("-m", "--models", default="minimax-h3",
                    help=f"comma-separated, preferred first. options: {','.join(video.REGISTRY)}")
    ap.add_argument("-q", "--quality", choices=["draft", "hd"], default="draft",
                    help="resolution tier per model (draft = cheapest usable)")
    ap.add_argument("--budget", type=float, default=15.0,
                    help="abort before rendering if estimated video cost for this brief exceeds this (USD)")
    ap.add_argument("--no-product-ref", action="store_true", help="skip product photo; pure text-to-video")
    ap.add_argument("--product-image", type=Path, default=None, help="use this product photo instead of scraping")
    ap.add_argument("--refresh-product", action="store_true", help="re-scrape the product photo (ignore cache)")
    ap.add_argument("--no-history", action="store_true", help="don't steer away from earlier runs' concepts")
    ap.add_argument("--from-run", type=Path, default=None,
                    help="reuse prompts+scores from an earlier run dir (no LLM spend); renders its shortlist")
    ap.add_argument("--prompts", default="", help="with --from-run: comma-separated prompt ids to render, e.g. p01,p04")
    ap.add_argument("--no-voiceover", action="store_true", help="finish without a voice-over")
    ap.add_argument("--no-endcard", action="store_true", help="finish without the brand end card")
    ap.add_argument("--no-multishot", action="store_true",
                    help="Kling: render shots as separate clips and stitch them, instead of one multi-shot generation")
    ap.add_argument("--chain-shots", action="store_true",
                    help="render shots one after another, each from the previous shot's last frame (slower; default: "
                         "shot 1 first, then the rest in parallel from its last frame)")
    ap.add_argument("--recalibrate", action="store_true",
                    help="let the judge re-check scores when the batch median is far from 70 (+~2 min; rarely "
                         "changes the ranking)")
    ap.add_argument("--human-mix", action="store_true",
                    help="with -k 2: one video with people and one with no people at all (product, places, light only)")
    ap.add_argument("--winner-only", action="store_true",
                    help="finish only the top video (default: every rendered video is finished as final.mp4, "
                         "final_2.mp4, ... - there is no video judge, so render exactly the videos you need with -k)")
    ap.add_argument("--finish-all", action="store_true", help=argparse.SUPPRESS)  # now the default; kept for old commands
    ap.add_argument("--coach", action="store_true",
                    help="ask the judge for full improvement plans for the revise step (one more call, ~1 min)")
    ap.add_argument("--rejudge", action="store_true",
                    help="re-judge revisions against their originals and keep the higher (one more judge call)")
    ap.add_argument("--no-revise", action="store_true",
                    help="skip revising the shortlist from the judge's feedback (saves ~3 min and ~$0.50)")
    ap.add_argument("--music", default="elevenlabs", choices=["elevenlabs", "lyria", "cassette", "none"],
                    help="music under the finished ad: elevenlabs ~$0.60 (default; section plan matched to the cuts), "
                         "lyria ~$0.10, cassette ~$0.02")
    ap.add_argument("--music-file", type=Path, default=None,
                    help="use this track (e.g. royalty-free) instead of generating music")
    ap.add_argument("--vocals", default="auto", choices=["auto", "on", "off"],
                    help="sung jingle built on the tagline, replacing the spoken voice-over: auto lets the music "
                         "direction decide (brand/emotional ads yes, comedy with a spoken line no)")
    ap.add_argument("--skip-video", action="store_true", help="stop after shortlisting (cheap prompt-stage testing)")
    ap.add_argument("--concurrency", type=int, default=8, help="parallel fal video jobs")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--writer-model", default=None,
                    help="OpenRouter model id for writing storyboards (default: --llm-model)")
    ap.add_argument("--llm-model", default=None, help="OpenRouter model id via fal, default anthropic/claude-opus-5.5")
    ap.add_argument("--insights", type=Path, action="append", default=[], help="extra insights file(s) from the scraper")
    ap.add_argument("--prompt-judge", default=None, help="module:Class (default: noslop.judges:AdPromptJudge = team judge in judge/; "
                         "old one: noslop.judges:RubricLLMPromptJudge)")
    ap.add_argument("--video-judge", default=None, help="module:Class (default: prompt-score passthrough)")
    a = ap.parse_args()

    if not os.environ.get("FAL_KEY"):
        sys.exit("FAL_KEY is not set (put it in .env)")
    sys.path.insert(0, os.getcwd())  # so teammates' judge modules in the repo are importable

    cfg = RunConfig(
        n_prompts=a.n_prompts,
        top_k=a.top_k,
        shots=a.shots,
        max_per_lens=a.max_per_lens,
        batch_timeout_s=a.batch_timeout,
        models=video.resolve_models([m.strip() for m in a.models.split(",") if m.strip()]),
        skip_video=a.skip_video,
        quality=a.quality,
        use_product_ref=not a.no_product_ref,
        product_image=a.product_image,
        refresh_product=a.refresh_product,
        use_history=not a.no_history,
        voiceover=not a.no_voiceover,
        end_card=not a.no_endcard,
        revise=not a.no_revise,
        finish_all=not a.winner_only,
        human_mix=a.human_mix,
        rejudge=a.rejudge,
        coach=a.coach,
        chain_shots=a.chain_shots,
        multishot=not a.no_multishot,
        recalibrate=a.recalibrate,
        music=None if a.music == "none" else a.music,
        music_file=a.music_file,
        vocals=a.vocals,
        from_run=a.from_run,
        prompt_ids=[x.strip() for x in a.prompts.split(",") if x.strip()],
        budget=a.budget,
        concurrency=a.concurrency,
        seed=a.seed,
        llm_model=a.llm_model,
        writer_model=a.writer_model,
        extra_insights=a.insights,
    )
    def judges():  # fresh per brief: the team judge holds per-run guidance
        return (load_plugin(a.prompt_judge) if a.prompt_judge else AdPromptJudge(),
                load_plugin(a.video_judge) if a.video_judge else PromptScoreVideoJudge())

    async def one(path: Path) -> bool:
        brief = load_brief(path)
        if len(a.briefs) > 1 and not a.sequential:
            set_tag(brief.slug)
        say(f"\n=== {path}")
        try:
            await run(brief, cfg, *judges())
            return True
        except Exception as e:
            say(f"!!! {path} failed: {type(e).__name__}: {e}", file=sys.stderr)
            return False

    async def run_all() -> int:  # one event loop for all briefs: fal's async client is loop-bound
        if a.sequential:
            ok = [await one(p) for p in a.briefs]
        else:  # hidden briefs land 20 min before the deadline: run them side by side
            ok = await asyncio.gather(*(one(p) for p in a.briefs))
        return sum(1 for x in ok if not x)

    sys.exit(1 if asyncio.run(run_all()) else 0)


def finish_main() -> None:
    """noslop-finish: add VO + end card to an already-rendered clip (cents; no re-render)."""
    load_dotenv()
    import json

    from .finish import finish
    from .pipeline import REPO_ROOT, _append_spend, _llm_cost_steps
    from .trace import Tracer
    from .types import PromptCandidate, load_brief

    from .product_image import find_logo
    ap = argparse.ArgumentParser(prog="noslop-finish")
    ap.add_argument("brief", type=Path)
    ap.add_argument("video", type=Path, help="rendered clip, e.g. outputs/<brief>/runs/<id>/videos/p01__minimax-h3.mp4")
    ap.add_argument("--run", type=Path, required=True, help="run dir holding prompts.json with this clip's prompt")
    ap.add_argument("--prompt", required=True, help="prompt id, e.g. p01")
    ap.add_argument("-o", "--out", type=Path, default=None, help="default: <video>_finished.mp4")
    ap.add_argument("--no-voiceover", action="store_true")
    ap.add_argument("--no-endcard", action="store_true")
    ap.add_argument("--music", default="elevenlabs", choices=["elevenlabs", "lyria", "cassette", "none"])
    ap.add_argument("--music-file", type=Path, default=None)
    ap.add_argument("--vocals", default="auto", choices=["auto", "on", "off"])
    a = ap.parse_args()
    if not os.environ.get("FAL_KEY"):
        sys.exit("FAL_KEY is not set (put it in .env)")

    brief = load_brief(a.brief)
    cand = next((PromptCandidate(**c) for c in json.loads((a.run / "prompts.json").read_text()) if c["id"] == a.prompt), None)
    if cand is None:
        sys.exit(f"{a.prompt} not in {a.run / 'prompts.json'}")
    out = a.out or a.video.with_name(a.video.stem + "_finished.mp4")
    tracer = Tracer(brief.path, out.with_suffix(".trace.json"))
    from .brief_read import BriefRead, as_block

    br_file = REPO_ROOT / "outputs" / brief.slug / "brief_read.json"
    ctx = as_block(BriefRead.model_validate_json(br_file.read_text())) if br_file.is_file() else ""
    made = asyncio.run(finish(brief, cand, a.video, out, tracer, voiceover=not a.no_voiceover,
                              end_card=not a.no_endcard, context=ctx, music=None if a.music == "none" else a.music,
                              music_file=a.music_file, vocals=a.vocals,
                              logo=find_logo(REPO_ROOT / "outputs" / brief.slug / "product")))
    tracer.finish(str(made))
    usd = _llm_cost_steps(tracer.doc["steps"])
    _append_spend(REPO_ROOT / "outputs", {"run_id": "finish-only", "brief": brief.slug, "stage": "finish",
                                          "llm_usd": round(usd, 4), "video_usd_est": 0.0})
    print(f"-> {made}  (cost ${usd:.3f})")
    sys.exit(0 if made != a.video else 1)
