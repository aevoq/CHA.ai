"""Stage 3: render shortlisted prompts on several fal video models in parallel.

Each registry entry maps our normalised (prompt, duration_s, aspect_ratio) onto
that endpoint's own argument schema (checked against fal's OpenAPI, Nov 2026),
plus its $/second so every run can be costed before it spends anything.
Add a model by adding an entry here. Registry order = cheapest first.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import fal_client
import httpx

from .trace import Tracer
from .types import PromptCandidate, VideoResult


def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


@dataclass(frozen=True)
class VideoModel:
    key: str
    endpoint: str
    build: Callable[[PromptCandidate, str], dict]  # (candidate, resolution) -> fal arguments
    usd_per_s: dict[str, float]  # resolution -> $/s, from fal model pages (2026-11-28); same for t2v and ref2v
    tiers: dict[str, str]  # quality tier -> resolution
    # reference-to-video: product photo guides appearance without being forced as the first frame
    ref_endpoint: str | None = None
    ref_field: str = "image_urls"
    ref_name: str = ""  # how this endpoint's prompt syntax names the first reference image

    def endpoint_for(self, ref_url: str | None) -> str:
        return self.ref_endpoint if ref_url and self.ref_endpoint else self.endpoint

    def args(self, c: PromptCandidate, quality: str, ref_url: str | None = None) -> dict:
        a = self.build(c, self.tiers[quality])
        if ref_url and self.ref_endpoint:
            who = f"{self.ref_name} shows" if self.ref_name else "The reference image shows"
            a["prompt"] = (f"{who} the exact product - keep its shape, colours, materials and details faithful "
                           f"to the reference. " + a["prompt"])
            a[self.ref_field] = [ref_url]
        return a

    def cost(self, c: PromptCandidate, quality: str) -> float:
        a = self.args(c, quality)
        return int(str(a["duration"]).rstrip("s")) * self.usd_per_s[self.tiers[quality]]


REGISTRY: dict[str, VideoModel] = {
    m.key: m
    for m in [
        VideoModel(
            "minimax-h3",
            "minimax/h3/text-to-video",
            lambda c, res: {
                "prompt": c.prompt,
                "duration": _clamp(c.duration_s, 5, 15),
                "aspect_ratio": c.aspect_ratio,
                "resolution": res,
            },
            {"480P": 0.05, "768P": 0.06, "2K": 0.13},
            {"draft": "768P", "hd": "2K"},
            "minimax/h3/reference-to-video", "reference_image_urls", "Image 1",
        ),
        VideoModel(
            "wan-3.0",
            "alibaba/wan-3.0/text-to-video",
            lambda c, res: {
                "prompt": c.prompt,
                "duration": _clamp(c.duration_s, 5, 10),
                "aspect_ratio": c.aspect_ratio,
                "resolution": res,
                "audio": True,
            },
            {"480p": 0.05, "720p": 0.10, "1080p": 0.20},
            {"draft": "720p", "hd": "1080p"},
            "alibaba/wan-3.0/reference-to-video", "reference_image_urls", "Image 1",
        ),
        VideoModel(
            "kling-v4",
            "kling/v4/text-to-video",
            lambda c, res: {
                "prompt": c.prompt,
                "duration": _clamp(c.duration_s, 3, 30),
                "aspect_ratio": c.aspect_ratio,
                "resolution": res,
            },
            {"720p": 0.157, "1080p": 0.235},
            {"draft": "720p", "hd": "1080p"},
            "kling/v4/reference-to-video", "image_urls", "@Image1",
        ),
        VideoModel(
            "veo-3.1",
            "fal-ai/veo3.1",
            lambda c, res: {
                "prompt": c.prompt,
                "duration": "4s" if c.duration_s <= 5 else "6s" if c.duration_s <= 7 else "8s",
                "aspect_ratio": c.aspect_ratio,
                "resolution": res,
                "generate_audio": True,
            },
            {"720p": 0.40, "1080p": 0.40},  # with audio
            {"draft": "720p", "hd": "1080p"},
            "fal-ai/veo3.1/reference-to-video", "image_urls", "",
        ),
        VideoModel(
            "seedance-2.5",
            "bytedance/seedance-2.5/us/text-to-video",
            lambda c, res: {
                "prompt": c.prompt,
                "duration": str(_clamp(c.duration_s, 4, 30)),
                "aspect_ratio": c.aspect_ratio,
                "resolution": res,
                "generate_audio": True,
            },
            {"480p": 0.2205, "720p": 0.473, "1080p": 1.164},
            {"draft": "480p", "hd": "720p"},
            "bytedance/seedance-2.5/us/reference-to-video", "image_urls", "@Image1",
        ),
    ]
}


def estimate_cost(candidates: list[PromptCandidate], models: list[VideoModel], quality: str) -> float:
    return sum(m.cost(c, quality) for c in candidates for m in models)


def resolve_models(keys: list[str]) -> list[VideoModel]:
    unknown = [k for k in keys if k not in REGISTRY]
    if unknown:
        raise SystemExit(f"unknown video model(s) {unknown}; choose from {sorted(REGISTRY)}")
    return [REGISTRY[k] for k in keys]


async def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(timeout=300, follow_redirects=True) as client:
        async with client.stream("GET", url) as r:
            r.raise_for_status()
            with dest.open("wb") as f:
                async for chunk in r.aiter_bytes():
                    f.write(chunk)


async def render_all(
    candidates: list[PromptCandidate],
    models: list[VideoModel],
    out_dir: Path,
    tracer: Tracer,
    *,
    quality: str = "draft",
    ref_url: str | None = None,
    concurrency: int = 8,
) -> list[VideoResult]:
    sem = asyncio.Semaphore(concurrency)
    total = len(candidates) * len(models)
    done = 0

    async def one(c: PromptCandidate, m: VideoModel) -> VideoResult:
        nonlocal done
        vid = f"{c.id}__{m.key}"
        args = m.args(c, quality, ref_url)
        endpoint = m.endpoint_for(ref_url)
        async with sem:
            with tracer.step(
                f"render-{vid}",
                model=endpoint,
                inputs={"prompt_id": c.id, "model_key": m.key, "quality": quality, "reference": bool(ref_url and m.ref_endpoint), "est_usd": round(m.cost(c, quality), 3)},
                prompt=c.prompt,
            ) as st:
                t0 = time.monotonic()
                try:
                    res = await fal_client.subscribe_async(endpoint, arguments=args, client_timeout=1200)
                    url = (res.get("video") or {}).get("url")
                    if not url:
                        raise RuntimeError(f"no video url in response keys={list(res)}")
                    dest = out_dir / f"{vid}.mp4"
                    await _download(url, dest)
                    st.tool_call(endpoint, args, {k: v for k, v in res.items() if k != "video"} | {"video_url": url})
                    vr = VideoResult(
                        id=vid, prompt_id=c.id, model_key=m.key, endpoint=endpoint, arguments=args,
                        ok=True, video_url=url, local_path=str(dest),
                    )
                except Exception as e:  # one failed render must not kill the run
                    st.tool_call(endpoint, args, {"error": f"{type(e).__name__}: {e}"})
                    vr = VideoResult(
                        id=vid, prompt_id=c.id, model_key=m.key, endpoint=endpoint, arguments=args,
                        ok=False, error=f"{type(e).__name__}: {e}",
                    )
                vr.duration_ms = int((time.monotonic() - t0) * 1000)
                st.output(ok=vr.ok, local_path=vr.local_path, error=vr.error)
        done += 1
        print(f"  [{done}/{total}] {vid}: {'ok' if vr.ok else 'FAILED ' + (vr.error or '')[:120]}")
        return vr

    return list(await asyncio.gather(*(one(c, m) for c in candidates for m in models)))
