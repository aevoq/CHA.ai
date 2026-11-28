"""CLI: python -m judge --brief briefs/02-nike.md --prompts prompts/ --out outputs/judge/nike"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .env import load_env
from .judge import run_judge
from .providers import ProviderError


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="python -m judge", description="Judge AI video-ad prompts and return the top 2.")
    ap.add_argument("--brief", required=True, help="Path to the brief (.md/.txt)")
    ap.add_argument("--prompts", required=True, nargs="+",
                    help="Prompt .txt/.md files and/or folders containing them")
    ap.add_argument("--out", default="outputs/judge", help="Output folder (default: outputs/judge)")
    ap.add_argument("--guidance", help="Optional .md with judging suggestions/decisions that refine the rubric "
                    "(default: JUDGE_GUIDANCE from .env, if set)")
    ap.add_argument("--provider", choices=["gemini", "fal"], help="Override JUDGE_PROVIDER from .env")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--env", help="Path to a .env file (default: ./.env)")
    ap.add_argument("--coach-top", type=int, help="How many top scorers get a full improvement plan "
                    "(default: JUDGE_COACH_TOP or 3; 0 = off)")
    ap.add_argument("--target-median", type=float, help="Calibration target for the batch median "
                    "(default: JUDGE_TARGET_MEDIAN or 70)")
    ap.add_argument("--no-recalibrate", action="store_true", help="Skip the one-off score re-check when the "
                    "batch median misses the target")
    ap.add_argument("--json", action="store_true", help="Print the full result JSON to stdout")
    args = ap.parse_args(argv)

    load_env(args.env)
    guidance = args.guidance or os.environ.get("JUDGE_GUIDANCE") or None
    try:
        result = run_judge(args.brief, args.prompts, args.out, args.provider, args.temperature,
                           guidance_path=guidance, coach_top=args.coach_top, target_median=args.target_median,
                           recalibrate=False if args.no_recalibrate else None)
    except (ProviderError, FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        if result["guidance_file"]:
            print(f"guidance: {result['guidance_file']} ({len(result['guidance_applied'])} points applied)")
            if any(v != d for v, d in zip(result["weights"].values(), (20, 15, 20, 20, 15, 10))):
                print(f"weights: {result['weights']}")
        cal = result["calibration"]
        print(f"median {cal['median_final']} (target {cal['target_median']})"
              + (f", re-checked from {cal['median_first_pass']}" if cal["recalibrated"] else ""))
        for r in result["results"]:
            flag = " DQ" if r["disqualified"] else (" fit<3" if r["scores"]["brief_fit"] < 3 else "")
            dup = f" (dup of {r['skipped_as_duplicate_of']})" if r["skipped_as_duplicate_of"] else ""
            star = " *coached" if r.get("coaching") else ""
            print(f"{r['weighted']:>5}  {r['file']}{flag}{dup}{star}")
        print()
        for t in result["top2"]:
            print(f"#{t['rank']} {t['file']} -> {args.out}/{t['output_file']}")
        if result["no_winner_reason"]:
            print(result["no_winner_reason"])
        print(f"feedback: {args.out}/feedback/index.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
