"""Run from inside this folder:

  python run.py collect     # YouTube + Reddit + manual URLs -> data/items.jsonl (scored)
  python run.py analyse     # per-post breakdowns -> data/analyses.jsonl
  python run.py synthesise  # contrast -> out/craft_guide.md etc.
  python run.py all
Options: --config config.toml  --no-images  --frames
"""
from __future__ import annotations

import argparse
import os
import tomllib
from pathlib import Path

from models import items_to_rows, read_jsonl, rows_to_items, write_jsonl
from scoring import score_items

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "out"


def load_env(path=HERE / ".env"):
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


def collect(cfg: dict, frames: bool) -> None:
    items = []
    yt = cfg.get("youtube", {})
    if yt.get("queries"):
        if not os.environ.get("YOUTUBE_API_KEY"):
            print("! YOUTUBE_API_KEY not set - skipping YouTube")
        else:
            import youtube
            for q in yt["queries"]:
                print(f"youtube: {q}")
                try:
                    got = youtube.search(q, max_results=yt.get("per_query", 50),
                                         published_within_days=yt.get("within_days", 730),
                                         video_duration=yt.get("duration", "short"))
                    items += got
                except Exception as e:
                    print(f"  ! {e}")
    rd = cfg.get("reddit", {})
    if rd.get("subreddits"):
        if not os.environ.get("REDDIT_CLIENT_ID"):
            print("! REDDIT_CLIENT_ID not set - skipping Reddit")
        else:
            import reddit
            for s in rd["subreddits"]:
                print(f"reddit: r/{s}")
                try:
                    items += reddit.top_posts(s, timeframe=rd.get("timeframe", "year"), limit=rd.get("per_sub", 100))
                except Exception as e:
                    print(f"  ! {e}")
    url_file = cfg.get("manual", {}).get("url_file")
    if url_file and not Path(url_file).is_absolute():
        url_file = HERE / url_file
    if url_file and Path(url_file).exists():
        import manual
        print(f"manual: {url_file}")
        items += manual.from_url_file(Path(url_file))

    # de-duplicate (same video can appear in several queries; keep first)
    seen, uniq = set(), []
    for it in items:
        if it.key not in seen:
            seen.add(it.key); uniq.append(it)
    score_items(uniq, hit_frac=cfg.get("scoring", {}).get("hit_frac", 0.3),
                baseline_frac=cfg.get("scoring", {}).get("baseline_frac", 0.3))

    keep = [it for it in uniq if it.tier in ("hit", "baseline")]
    print(f"enriching {len(keep)} hits/baselines with comments + transcripts")
    if os.environ.get("YOUTUBE_API_KEY"):
        import youtube
        youtube.add_top_comments(keep); youtube.add_transcripts(keep)
    if os.environ.get("REDDIT_CLIENT_ID"):
        import reddit
        reddit.add_top_comments(keep)
    if frames:
        import manual
        manual.extract_frames(keep, DATA / "frames")

    write_jsonl(DATA / "items.jsonl", items_to_rows(uniq))
    tiers = {t: sum(1 for i in uniq if i.tier == t) for t in ("hit", "middle", "baseline")}
    print(f"saved {len(uniq)} posts -> data/items.jsonl  {tiers}")


def main():
    ap = argparse.ArgumentParser(prog="run.py")
    ap.add_argument("step", choices=["collect", "analyse", "analyze", "synthesise", "synthesize", "all"])
    ap.add_argument("--config", default=str(HERE / "config.toml"))
    ap.add_argument("--no-images", action="store_true", help="text-only analysis (cheaper)")
    ap.add_argument("--frames", action="store_true", help="download low-res copies and pull frames (needs yt-dlp + ffmpeg)")
    args = ap.parse_args()
    load_env()
    cfg = tomllib.loads(Path(args.config).read_text()) if Path(args.config).exists() else {}

    if args.step in ("collect", "all"):
        collect(cfg, args.frames)
    if args.step in ("analyse", "analyze", "all"):
        from analyze import analyze
        items = rows_to_items(read_jsonl(DATA / "items.jsonl"))
        analyze(items, DATA / "analyses.jsonl", use_images=not args.no_images,
                workers=cfg.get("analysis", {}).get("workers", 6))
    if args.step in ("synthesise", "synthesize", "all"):
        from synthesize import synthesize
        synthesize(read_jsonl(DATA / "analyses.jsonl"), OUT)


if __name__ == "__main__":
    main()
