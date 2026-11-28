"""Stage 3: render shortlisted prompts on several fal video models in parallel.

Each registry entry maps our normalised (prompt, duration_s, aspect_ratio) onto
that endpoint's own argument schema (checked against fal's OpenAPI, Nov 2026),
plus its $/second so every run can be costed before it spends anything.
Add a model by adding an entry here. Registry order = cheapest first.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import fal_client
import httpx

from .prompts import compact_prompt
from .log import say
from . import llm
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
    # chaining storyboard shots: start the next shot from the previous shot's last frame
    i2v_endpoint: str | None = None
    i2v_field: str = "image_url"
    i2v_drop: tuple[str, ...] = ()  # args the i2v endpoint doesn't take (the start image sets the canvas)
    ref_start_field: str | None = None  # ref endpoint that ALSO takes a start frame (keeps the product ref too)
    # native multi-shot: the whole storyboard as ONE generation with real cuts (one world, continuous audio)
    multi_field: str | None = None
    multi_limit: int = 512  # max characters per shot prompt

    def ref_label(self, i: int) -> str:
        """How the prompt refers to reference image i (1-based) on this endpoint."""
        if not self.ref_name:
            return ["The first reference image", "The second reference image", "The third reference image"][i - 1]
        return self.ref_name.replace("1", str(i))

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
        """$ estimate; storyboards are the sum of their shots (i2v/ref2v priced like t2v)."""
        parts = [shot_candidate(c, sh) for sh in c.shots] if c.shots else [c]
        return sum(int(str(self.build(x, self.tiers[quality])["duration"]).rstrip("s")) * self.usd_per_s[self.tiers[quality]]
                   for x in parts)

    def shot_call(self, sc: PromptCandidate, quality: str, transition: str, product_url: str | None,
                  prev_frame_url: str | None, logo_url: str | None = None) -> tuple[str, dict, str]:
        """(endpoint, arguments, mode) for one storyboard shot."""
        a = self.build(sc, self.tiers[quality])
        keep = "keep its shape, colours, materials and details faithful to the reference"
        logo_line = ("shows the brand's mark: wherever the brand mark appears on the product or clothing, draw exactly "
                     "this shape (never invent another logo, and don't show this image itself).")
        if transition == "continue" and prev_frame_url:
            if self.ref_start_field and self.ref_endpoint and (product_url or logo_url):
                refs, lines = [], []
                if product_url:
                    refs.append(product_url)
                    lines.append(f"{self.ref_label(len(refs))} shows the exact product - {keep}.")
                if logo_url:
                    refs.append(logo_url)
                    lines.append(f"{self.ref_label(len(refs))} {logo_line}")
                a["prompt"] = (" ".join(lines) + " Start exactly from the given first frame and continue the action "
                               "seamlessly. " + a["prompt"])
                a[self.ref_field], a[self.ref_start_field] = refs, prev_frame_url
                return self.ref_endpoint, a, "ref+start"
            if self.i2v_endpoint:
                a["prompt"] = "Continue seamlessly from the start frame; keep the product exactly as shown. " + a["prompt"]
                for k in self.i2v_drop:
                    a.pop(k, None)
                a[self.i2v_field] = prev_frame_url
                return self.i2v_endpoint, a, "i2v"
        if self.ref_endpoint and (product_url or prev_frame_url or logo_url):
            refs, lines = [], []
            if product_url:
                refs.append(product_url)
                lines.append(f"{self.ref_label(len(refs))} shows the exact product - {keep}.")
            if logo_url:
                refs.append(logo_url)
                lines.append(f"{self.ref_label(len(refs))} {logo_line}")
            if prev_frame_url and transition != "first":
                refs.append(prev_frame_url)
                lines.append(f"{self.ref_label(len(refs))} is the previous shot: keep the same character, setting, "
                             f"light and colour palette, seen from the new angle described.")
            a["prompt"] = " ".join(lines) + " " + a["prompt"]
            a[self.ref_field] = refs
            return self.ref_endpoint, a, "ref"
        return self.endpoint, a, "t2v"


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
            "minimax/h3/image-to-video", "image_url", ("aspect_ratio",),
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
            "alibaba/wan-3.0/image-to-video", "start_image_url", ("aspect_ratio",),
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
            "kling/v4/image-to-video", "start_image_url", ("aspect_ratio",), "start_image_url",
            multi_field="multi_prompt",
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
            "fal-ai/veo3.1/image-to-video", "image_url", ("aspect_ratio",),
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
            "bytedance/seedance-2.5/us/image-to-video", "image_url", ("aspect_ratio",),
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


def shot_candidate(c: PromptCandidate, sh: dict) -> PromptCandidate:
    return PromptCandidate(id=f"{c.id}s{sh['n']}", lens=c.lens, concept=c.concept, prompt=sh["prompt"],
                           scene=sh["scene"], duration_s=sh["duration_s"], aspect_ratio=c.aspect_ratio)


def last_frame(video: Path, dest: Path) -> Path:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-sseof", "-0.1", "-i", str(video), "-frames:v", "1", str(dest)],
                   check=True, capture_output=True)
    return dest


def stitch(parts: list[Path], transitions: list[str], dest: Path) -> float:
    """Concatenate shots at the first shot's size/24 fps. 'continue' shots drop their first frames (they repeat
    the previous last frame); every shot gets 40 ms audio fades so cuts don't click. Returns total seconds."""
    from .finish import probe

    info = [probe(p) for p in parts]
    w, h = info[0][1], info[0][2]
    cmd = ["ffmpeg", "-v", "error", "-y"]
    for p in parts:
        cmd += ["-i", str(p)]
    n_in = len(parts)
    filters, labels, total = [], [], 0.0
    for i, (dur, _, _, has_audio) in enumerate(info):
        start = 0.08 if transitions[i] == "continue" else 0.0
        d = max(0.5, dur - start)
        total += d
        filters.append(f"[{i}:v]trim=start={start:.3f}:duration={d:.3f},setpts=PTS-STARTPTS,"
                       f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,"
                       f"setsar=1,fps=24,format=yuv420p[v{i}]")
        if has_audio:
            src = f"[{i}:a]"
        else:
            cmd += ["-f", "lavfi", "-t", f"{dur:.3f}", "-i", "anullsrc=r=44100:cl=stereo"]
            src = f"[{n_in}:a]"
            n_in += 1
        filters.append(f"{src}aresample=44100,aformat=channel_layouts=stereo,atrim=start={start:.3f}:duration={d:.3f},"
                       f"asetpts=PTS-STARTPTS,afade=t=in:d=0.04,afade=t=out:st={max(0.0, d - 0.04):.3f}:d=0.04[a{i}]")
        labels.append(f"[v{i}][a{i}]")
    filters.append("".join(labels) + f"concat=n={len(parts)}:v=1:a=1[v][a]")
    cmd += ["-filter_complex", ";".join(filters), "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-crf", "18",
            "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
            str(dest)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return total


def multishot_call(m: VideoModel, c: PromptCandidate, quality: str, product_url: str | None,
                   logo_url: str | None) -> tuple[str, dict]:
    """(endpoint, arguments) rendering the whole storyboard in one call via the model's multi-shot field."""
    refs = [u for u in (product_url, logo_url) if u]
    a = m.build(c, m.tiers[quality])
    a.pop("prompt", None)
    labels = {u: m.ref_label(i + 1) for i, u in enumerate(refs)} if m.ref_endpoint else {}
    pre = []
    if product_url and product_url in labels:
        pre.append(f"{labels[product_url]} is the exact product - keep its shape, colours and details.")
    if logo_url and logo_url in labels:
        pre.append(f"{labels[logo_url]} is the brand mark - draw exactly this shape wherever it appears.")
    shots = []
    for i, sh in enumerate(c.shots):
        sc = dict(sh["scene"])
        beats = json.loads(sc.pop("beats")) if sc.get("beats") else None
        prefix = " ".join(pre) if i == 0 else (f"Same product as {labels[product_url]}." if product_url in labels else "")
        shots.append({"prompt": compact_prompt(sc, beats, m.multi_limit, prefix, first=i == 0),
                      "duration": int(sh["duration_s"])})
    a[m.multi_field] = shots
    a["duration"] = _clamp(sum(x["duration"] for x in shots), 3, 30)
    if refs and m.ref_endpoint:
        a[m.ref_field] = refs
        return m.ref_endpoint, a
    return m.endpoint, a


async def _render_multishot(c: PromptCandidate, m: VideoModel, out_dir: Path, tracer: Tracer, quality: str,
                            ref_url: str | None, logo_url: str | None, sem: asyncio.Semaphore) -> VideoResult:
    """The storyboard as ONE generation with real cuts. The retry drops the logo reference."""
    vid = f"{c.id}__{m.key}"
    dest = out_dir / f"{vid}.mp4"
    t0 = time.monotonic()
    err = None
    for attempt in (1, 2):
        endpoint, args = multishot_call(m, c, quality, ref_url, logo_url if attempt == 1 else None)
        async with sem:
            with tracer.step(f"render-{vid}-multishot", model=endpoint,
                             inputs={"prompt_id": c.id, "model_key": m.key, "mode": "multi-shot", "attempt": attempt,
                                     "shots": len(c.shots), "logo_ref": bool(logo_url) and attempt == 1,
                                     "est_usd": round(m.cost(c, quality), 3)},
                             prompt="\n".join(x["prompt"] for x in args[m.multi_field])) as st:
                try:
                    res = await llm.with_retry(lambda: fal_client.subscribe_async(endpoint, arguments=args, client_timeout=1200))
                    url = (res.get("video") or {}).get("url")
                    if not url:
                        raise RuntimeError(f"no video url in response keys={list(res)}")
                    await _download(url, dest)
                    st.tool_call(endpoint, args, {k: v for k, v in res.items() if k != "video"} | {"video_url": url})
                    st.output(ok=True, local_path=str(dest))
                    info = [{"n": sh["n"], "transition": "cut", "mode": "multi-shot", "endpoint": endpoint,
                             "prompt": x["prompt"], "duration_s": x["duration"]}
                            for sh, x in zip(c.shots, args[m.multi_field])]
                    return VideoResult(id=vid, prompt_id=c.id, model_key=m.key, endpoint=endpoint, arguments=args,
                                       ok=True, video_url=url, local_path=str(dest), shots=info,
                                       duration_ms=int((time.monotonic() - t0) * 1000))
                except Exception as e:
                    err = f"{type(e).__name__}: {e}"
                    st.tool_call(endpoint, args, {"error": err})
                    st.output(ok=False, error=err)
    return VideoResult(id=vid, prompt_id=c.id, model_key=m.key, endpoint="multi-shot", arguments={}, ok=False,
                       error=err, duration_ms=int((time.monotonic() - t0) * 1000))


async def _render_shot(c: PromptCandidate, m: VideoModel, sh: dict, transition: str, out_dir: Path, tracer: Tracer,
                       quality: str, ref_url: str | None, logo_url: str | None, prev_frame_url: str | None,
                       sem: asyncio.Semaphore) -> tuple[Path | None, dict, str | None]:
    """One shot, one retry. Returns (local mp4 or None, shot info, error)."""
    vid = f"{c.id}__{m.key}"
    sc = shot_candidate(c, sh)
    dest = out_dir / f"{vid}_shot{sh['n']}.mp4"
    err, url = None, None
    for attempt in (1, 2):  # failed fal requests aren't billed
        # the retry drops the logo reference, in case this endpoint rejects the extra image
        endpoint, args, mode = m.shot_call(sc, quality, transition, ref_url, prev_frame_url,
                                           logo_url if attempt == 1 else None)
        async with sem:
            with tracer.step(f"render-{vid}-shot{sh['n']}", model=endpoint,
                             inputs={"prompt_id": c.id, "model_key": m.key, "shot": sh["n"], "purpose": sh["purpose"],
                                     "transition": transition, "planned_transition": sh["transition"], "mode": mode,
                                     "attempt": attempt, "logo_ref": bool(logo_url) and attempt == 1,
                                     "est_usd": round(m.cost(sc, quality), 3)},
                             prompt=args["prompt"]) as st:
                try:
                    res = await llm.with_retry(lambda: fal_client.subscribe_async(endpoint, arguments=args, client_timeout=1200))
                    url = (res.get("video") or {}).get("url")
                    if not url:
                        raise RuntimeError(f"no video url in response keys={list(res)}")
                    await _download(url, dest)
                    st.tool_call(endpoint, args, {k: v for k, v in res.items() if k != "video"} | {"video_url": url})
                    st.output(ok=True, local_path=str(dest))
                    err = None
                except Exception as e:
                    err = f"{type(e).__name__}: {e}"
                    st.tool_call(endpoint, args, {"error": err})
                    st.output(ok=False, error=err)
        if err is None:
            break
    info = {"n": sh["n"], "transition": transition, "mode": mode, "endpoint": endpoint, "arguments": args,
            "video_url": url, "local_path": str(dest)}
    return (dest if err is None else None), info, err


async def _render_storyboard(c: PromptCandidate, m: VideoModel, out_dir: Path, tracer: Tracer, quality: str,
                             ref_url: str | None, sem: asyncio.Semaphore, logo_url: str | None = None,
                             chain: bool = False) -> VideoResult:
    """Shot 1 first; every later shot is conditioned on shot 1's last frame (same character, setting, light).

    Default (chain=False): shots 2..n render in PARALLEL from shot 1's last frame - about a third of the wall time
    of chaining. Shot 2 can still "continue" seamlessly from shot 1; later "continue" shots become cuts.
    chain=True: the original sequential chain, each shot from the previous shot's last frame.
    """
    vid = f"{c.id}__{m.key}"
    t0 = time.monotonic()

    def fail(err: str, info: list[dict]) -> VideoResult:
        return VideoResult(id=vid, prompt_id=c.id, model_key=m.key, endpoint="storyboard", arguments={}, ok=False,
                           error=err, shots=info, duration_ms=int((time.monotonic() - t0) * 1000))

    async def frame_url(part: Path, n: int) -> str:
        return await llm.with_retry(lambda: fal_client.upload_file_async(last_frame(part, out_dir / f"{vid}_shot{n}_last.png")))

    first, rest = c.shots[0], c.shots[1:]
    part, info, err = await _render_shot(c, m, first, first["transition"], out_dir, tracer, quality, ref_url,
                                         logo_url, None, sem)
    if err:
        return fail(f"shot {first['n']}: {err}", [info])
    parts, shot_info, transitions = [part], [info], [first["transition"]]
    if rest:
        prev = await frame_url(part, first["n"])
        if chain:
            for sh in rest:
                part, info, err = await _render_shot(c, m, sh, sh["transition"], out_dir, tracer, quality, ref_url,
                                                     logo_url, prev, sem)
                shot_info.append(info)
                if err:
                    return fail(f"shot {sh['n']}: {err}", shot_info)
                parts.append(part)
                transitions.append(sh["transition"])
                if sh is not rest[-1]:
                    prev = await frame_url(part, sh["n"])
        else:
            eff = [sh["transition"] if k == 0 else "cut" for k, sh in enumerate(rest)]
            done = await asyncio.gather(*(
                _render_shot(c, m, sh, t, out_dir, tracer, quality, ref_url, logo_url, prev, sem)
                for sh, t in zip(rest, eff)))
            for sh, t, (part, info, err) in zip(rest, eff, done):
                shot_info.append(info)
                if err:
                    return fail(f"shot {sh['n']}: {err}", shot_info)
                parts.append(part)
                transitions.append(t)
    final = out_dir / f"{vid}.mp4"
    with tracer.step(f"stitch-{vid}", inputs={"shots": [str(p) for p in parts], "transitions": transitions}) as st:
        total = stitch(parts, transitions, final)
        st.output(local_path=str(final), duration_s=round(total, 3))
    return VideoResult(id=vid, prompt_id=c.id, model_key=m.key, endpoint="storyboard",
                       arguments={"shots": [x["endpoint"] for x in shot_info]}, ok=True, local_path=str(final),
                       shots=shot_info, duration_ms=int((time.monotonic() - t0) * 1000))


async def render_all(
    candidates: list[PromptCandidate],
    models: list[VideoModel],
    out_dir: Path,
    tracer: Tracer,
    *,
    quality: str = "draft",
    ref_url: str | None = None,
    concurrency: int = 8,
    logo_url: str | None = None,
    chain: bool = False,
    multishot: bool = True,
) -> list[VideoResult]:
    sem = asyncio.Semaphore(concurrency)
    total = len(candidates) * len(models)
    done = 0

    async def one(c: PromptCandidate, m: VideoModel) -> VideoResult:
        nonlocal done
        if len(c.shots) > 1:
            try:
                vr = None
                if m.multi_field and multishot and not chain:  # one generation with real cuts; else render shots separately
                    vr = await _render_multishot(c, m, out_dir, tracer, quality, ref_url, logo_url, sem)
                    if not vr.ok:
                        say(f"  ! multi-shot failed ({(vr.error or '')[:120]}); rendering shots separately")
                if vr is None or not vr.ok:
                    vr = await _render_storyboard(c, m, out_dir, tracer, quality, ref_url, sem, logo_url, chain)
            except Exception as e:  # stitching/upload problems must not kill the run
                vr = VideoResult(id=f"{c.id}__{m.key}", prompt_id=c.id, model_key=m.key, endpoint="storyboard",
                                 arguments={}, ok=False, error=f"{type(e).__name__}: {e}")
            done += 1
            say(f"  [{done}/{total}] {vr.id}: {'ok' if vr.ok else 'FAILED ' + (vr.error or '')[:160]}")
            return vr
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
                    res = await llm.with_retry(lambda: fal_client.subscribe_async(endpoint, arguments=args, client_timeout=1200))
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
        say(f"  [{done}/{total}] {vid}: {'ok' if vr.ok else 'FAILED ' + (vr.error or '')[:120]}")
        return vr

    return list(await asyncio.gather(*(one(c, m) for c in candidates for m in models)))
