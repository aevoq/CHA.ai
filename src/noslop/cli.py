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
    from .judges import PromptScoreVideoJudge, RubricLLMPromptJudge, load_plugin
    from .pipeline import RunConfig, run
    from .types import load_brief

    ap = argparse.ArgumentParser(prog="noslop", description="brief -> prompts -> judge -> videos -> final.mp4 + traces.json")
    ap.add_argument("briefs", nargs="+", type=Path, help="one or more brief .md files")
    ap.add_argument("-n", "--n-prompts", type=int, default=50)
    ap.add_argument("-k", "--top-k", type=int, default=10)
    ap.add_argument("--max-per-lens", type=int, default=3, help="diversity cap on the shortlist")
    ap.add_argument("-m", "--models", default="minimax-h3,kling-v4",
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
    ap.add_argument("--skip-video", action="store_true", help="stop after shortlisting (cheap prompt-stage testing)")
    ap.add_argument("--concurrency", type=int, default=8, help="parallel fal video jobs")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--llm-model", default=None, help="OpenRouter model id via fal, default anthropic/claude-opus-5.5")
    ap.add_argument("--insights", type=Path, action="append", default=[], help="extra insights file(s) from the scraper")
    ap.add_argument("--prompt-judge", default=None, help="module:Class (default: rubric LLM judge)")
    ap.add_argument("--video-judge", default=None, help="module:Class (default: prompt-score passthrough)")
    a = ap.parse_args()

    if not os.environ.get("FAL_KEY"):
        sys.exit("FAL_KEY is not set (put it in .env)")
    sys.path.insert(0, os.getcwd())  # so teammates' judge modules in the repo are importable

    cfg = RunConfig(
        n_prompts=a.n_prompts,
        top_k=a.top_k,
        max_per_lens=a.max_per_lens,
        models=video.resolve_models([m.strip() for m in a.models.split(",") if m.strip()]),
        skip_video=a.skip_video,
        quality=a.quality,
        use_product_ref=not a.no_product_ref,
        product_image=a.product_image,
        refresh_product=a.refresh_product,
        use_history=not a.no_history,
        from_run=a.from_run,
        prompt_ids=[x.strip() for x in a.prompts.split(",") if x.strip()],
        budget=a.budget,
        concurrency=a.concurrency,
        seed=a.seed,
        llm_model=a.llm_model,
        extra_insights=a.insights,
    )
    pj = load_plugin(a.prompt_judge) if a.prompt_judge else RubricLLMPromptJudge()
    vj = load_plugin(a.video_judge) if a.video_judge else PromptScoreVideoJudge()

    async def run_all() -> int:
        failed = 0
        for path in a.briefs:  # one event loop for all briefs: fal's async client is loop-bound
            print(f"\n=== {path}")
            try:
                await run(load_brief(path), cfg, pj, vj)
            except Exception as e:
                failed += 1
                print(f"!!! {path} failed: {type(e).__name__}: {e}", file=sys.stderr)
        return failed

    sys.exit(1 if asyncio.run(run_all()) else 0)
