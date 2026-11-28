"""Hand-picked URLs (award winners, ads your team loves, public TikTok/IG/Vimeo links).

Uses yt-dlp for metadata (`pip install yt-dlp`). Only use it on public posts and
respect each platform's terms; this reads metadata and, with --frames, a
low-res copy that's deleted after frames are extracted.
"""
from __future__ import annotations

import hashlib
import subprocess
import tempfile
from pathlib import Path

from models import Item


def from_url_file(path: Path) -> list[Item]:
    urls = [l.strip() for l in path.read_text().splitlines() if l.strip() and not l.startswith("#")]
    if not urls:
        return []
    try:
        import yt_dlp
    except ImportError:
        print("  ! yt-dlp not installed - skipping manual URLs (pip install yt-dlp)")
        return []
    items = []
    with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True, "no_warnings": True}) as ydl:
        for url in urls:
            try:
                info = ydl.extract_info(url, download=False)
            except Exception as e:
                print(f"  ! skipped {url}: {e}")
                continue
            d = info.get("upload_date") or ""
            items.append(Item(
                source="manual", id=info.get("id") or hashlib.md5(url.encode()).hexdigest()[:12], url=url,
                title=info.get("title") or "", description=(info.get("description") or "")[:2000],
                author=info.get("uploader") or "",
                published_at=f"{d[:4]}-{d[4:6]}-{d[6:]}" if len(d) == 8 else "",
                duration_s=info.get("duration"), views=info.get("view_count"), likes=info.get("like_count"),
                comments=info.get("comment_count"), author_followers=info.get("channel_follower_count"),
                thumbnail_url=info.get("thumbnail"), query="manual",
                tier="hit",  # you chose these as exemplars
            ))
    return items


def extract_frames(items: list[Item], out_dir: Path, n_spread: int = 4) -> None:
    """Grab hook frames (0.5s, 1.5s, 3s) + n_spread frames across the video.
    Needs yt-dlp and ffmpeg. Frames let the analyser *see* pacing and style, not just read titles."""
    try:
        import yt_dlp
    except ImportError:
        print("  ! yt-dlp not installed - skipping --frames")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    for it in items:
        if it.frames or not it.duration_s:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            try:
                with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "format": "worst[ext=mp4]/worst",
                                       "outtmpl": f"{tmp}/v.%(ext)s"}) as ydl:
                    ydl.download([it.url])
                src = next(Path(tmp).glob("v.*"))
            except Exception as e:
                print(f"  ! no frames for {it.url}: {e}")
                continue
            dur = it.duration_s
            stamps = [0.5, 1.5, 3.0] + [dur * (k + 1) / (n_spread + 1) for k in range(n_spread)]
            for k, t in enumerate(s for s in stamps if s < dur):
                dst = out_dir / f"{it.source}_{it.id}_{k:02d}.jpg"
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(src),
                                "-frames:v", "1", "-vf", "scale=512:-2", str(dst)], check=False)
                if dst.exists():
                    it.frames.append(str(dst))
