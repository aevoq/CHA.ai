"""Stage 6: finish the winning clip into an ad - voice-over (A) + end card (D).

last frame + brief + concept -> vision LLM decides: VO line (or none), voice, brand
name, tagline, where the card goes (the prompt reserved negative space) and text
colour -> ElevenLabs v3 TTS -> Pillow renders the card -> ffmpeg mixes VO over the
ducked native audio and fades the card in over the last ~2 s (freezing the last
frame if the VO needs more time).

Runs on one video per brief, so it costs cents. Any failure keeps the raw clip.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import fal_client
import httpx
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pydantic import BaseModel

from .log import say
from . import llm
from .trace import Tracer
from .types import Brief, PromptCandidate

VISION = "openrouter/router/vision"
TTS = "fal-ai/elevenlabs/tts/eleven-v3"
TTS_USD_PER_CHAR = 0.10 / 1000  # fal model page, 2026-11-28
VOICES = {
    "Aria": "female, warm, expressive",
    "Sarah": "female, soft, young",
    "Laura": "female, upbeat, quirky",
    "Charlotte": "female, smooth, seductive",
    "Alice": "female, British, confident",
    "Matilda": "female, friendly, warm",
    "Lily": "female, British, raspy",
    "Roger": "male, confident, casual",
    "George": "male, British, warm storyteller",
    "Callum": "male, intense, gravelly",
    "Liam": "male, young, articulate",
    "Will": "male, friendly, chill",
    "Eric": "male, smooth, trustworthy",
    "Chris": "male, natural, casual",
    "Brian": "male, deep, resonant",
    "Daniel": "male, British, authoritative",
    "River": "neutral, calm, relaxed",
}
POSITIONS = ("top-left", "top", "top-right", "left", "center", "right", "bottom-left", "bottom", "bottom-right")
CARD_S = 2.2  # end card on screen for the last N seconds
FONT_CANDIDATES = [
    os.environ.get("NOSLOP_FONT", ""),
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Avenir Next.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


class FinishPlan(BaseModel):
    voiceover: str = ""  # empty = no VO (as written, for the trace)
    voiceover_spoken: str = ""  # same line spelled for TTS, e.g. "K.O. two" for "K.O. II"
    delivery: str = ""  # ElevenLabs v3 audio tag, e.g. "[confident]"
    voice: str = "Roger"
    brand: str
    tagline: str = ""
    position: str = "bottom-left"
    text_color: str = "light"  # light | dark
    reason: str = ""


PLAN_PROMPT = """You are the finishing editor for a short video ad. The image is the FINAL FRAME of the clip.

# Brief
{brief}
{context}
# The clip
Concept: {concept}
Video prompt: {prompt}
Length: {duration:.1f} s. The native soundtrack already has: {audio}{dialogue_note}
{plan_note}
# Decide
1. voiceover: ONE short spoken line, at most {max_words} words (it must fit in ~{max_vo:.1f} s and must NOT talk over the
   opening hook) that lands the idea and names the brand or product once. Match the clip's tone (deadpan clip -> dry understatement; epic clip -> confident). No claims that are not
   in the brief. Use "" (no VO) only if the clip is clearly stronger with sound alone.
   voiceover_spoken: the same line written exactly as a TTS engine should say it - spell out roman numerals, model
   numbers, symbols and abbreviations the way a native speaker would say them (e.g. "K.O. II" -> "K.O. two",
   "EP-133" -> "E P one thirty-three"). Identical to voiceover if nothing needs respelling.
2. delivery: one ElevenLabs v3 audio tag for the read, e.g. [confident], [dryly], [warmly], [excited], [sarcastically].
   The line must be clearly audible over the clip's sound effects: never [whispers], [softly] or anything breathy.
3. voice: one of {voices}
4. brand: the brand/product name exactly as it should appear on screen (short).
5. tagline: max 6 words, or "". It appears under the brand. Must not repeat the voiceover verbatim. Write an ORIGINAL
   line for this ad: never the brand's existing slogan or a famous campaign line, and nothing from the banned
   obvious ideas above.
6. position: where the end card goes - pick the emptiest, calmest area of this frame, one of {positions}.
7. text_color: "light" or "dark", whichever contrasts with that area of the frame.

Return ONLY JSON with keys: voiceover, voiceover_spoken, delivery, voice, brand, tagline, position, text_color, reason"""


MAX_TEMPO = 1.15  # speed up slow reads by at most this much before freezing the last frame


def vo_target_s(duration: float) -> float:
    """VO should fill at most ~55% of the clip so the opening hook plays clean."""
    return max(2.0, duration * 0.55)


def vo_max_words(duration: float) -> int:
    return max(4, min(12, int(vo_target_s(duration) * 2.2)))  # ~2.2 words/s for an unhurried ad read


def dialogue_start(cand: PromptCandidate, actual_s: float) -> float | None:
    """If the last shot has spoken dialogue, when it starts (scaled to the real stitched length)."""
    if len(cand.shots) < 2:
        return None
    last = cand.shots[-1]
    audio = last["scene"].get("audio", "")
    if "dialogue" not in audio.lower() and '"' not in audio:
        return None
    planned = cand.shots[-1]["t1"] or actual_s
    return last["t0"] * actual_s / planned


def probe(path: Path) -> tuple[float, int, int, bool]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    d = json.loads(out)
    v = next(s for s in d["streams"] if s["codec_type"] == "video")
    has_audio = any(s["codec_type"] == "audio" for s in d["streams"])
    return float(d["format"]["duration"]), int(v["width"]), int(v["height"]), has_audio


def _font(size: int, style: str = "Bold") -> ImageFont.FreeTypeFont:
    """First available candidate font, picking the face whose style name matches (collections hold many)."""
    for path in FONT_CANDIDATES:
        if not (path and Path(path).is_file()):
            continue
        fallback = None
        for i in range(32):
            try:
                f = ImageFont.truetype(path, size, index=i)
            except OSError:
                break
            fallback = fallback or f
            if f.getname()[1] == style:
                return f
        if fallback:
            return fallback
    return ImageFont.load_default(size=size)


def render_card(plan: FinishPlan, w: int, h: int, dest: Path) -> None:
    """Transparent full-frame PNG with brand (+ tagline) placed in the requested area."""
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    # size from the short side (vertical video!), then shrink until the block fits the frame width
    side = min(w, h)
    brand_px, tag_px = int(side * 0.12), int(side * 0.055)
    max_w = w - 2 * int(side * 0.07)
    while True:
        brand_f, tag_f = _font(max(14, brand_px), "Bold"), _font(max(10, tag_px), "Medium")
        widest = max(draw.textbbox((0, 0), t, font=f)[2] for t, f in
                     [(plan.brand, brand_f)] + ([(plan.tagline, tag_f)] if plan.tagline else []))
        if widest <= max_w or brand_px <= 14:
            break
        brand_px, tag_px = int(brand_px * 0.92), int(tag_px * 0.92)
    fg = (255, 255, 255, 255) if plan.text_color != "dark" else (20, 20, 20, 255)
    shadow = (0, 0, 0, 140) if plan.text_color != "dark" else (255, 255, 255, 120)
    lines = [(plan.brand, brand_f)] + ([(plan.tagline, tag_f)] if plan.tagline else [])
    sizes = [draw.textbbox((0, 0), t, font=f) for t, f in lines]
    gap = int(h * 0.015)
    block_w = max(b[2] - b[0] for b in sizes)
    block_h = sum(b[3] - b[1] for b in sizes) + gap * (len(lines) - 1)
    m = int(min(w, h) * 0.07)
    pos = plan.position if plan.position in POSITIONS else "bottom-left"
    x = m if "left" in pos else w - m - block_w if "right" in pos else (w - block_w) // 2
    y = m if pos.startswith("top") else h - m - block_h if pos.startswith("bottom") else (h - block_h) // 2
    align_right, align_center = "right" in pos, not ("left" in pos or "right" in pos)
    # soft scrim behind the text block so it reads over busy frames
    scrim = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    pad = int(h * 0.05)
    tone = (0, 0, 0, 110) if plan.text_color != "dark" else (255, 255, 255, 110)
    ImageDraw.Draw(scrim).rounded_rectangle((x - pad, y - pad, x + block_w + pad, y + block_h + pad), radius=pad, fill=tone)
    img = Image.alpha_composite(img, scrim.filter(ImageFilter.GaussianBlur(pad * 0.8)))
    draw = ImageDraw.Draw(img)
    for (text, f), b in zip(lines, sizes):
        lw = b[2] - b[0]
        lx = x + (block_w - lw if align_right else (block_w - lw) // 2 if align_center else 0) - b[0]
        off = max(1, h // 360)
        draw.text((lx + off, y - b[1] + off), text, font=f, fill=shadow)
        draw.text((lx, y - b[1]), text, font=f, fill=fg)
        y += (b[3] - b[1]) + gap
    img.save(dest)


def compose(video: Path, card: Path | None, vo: Path | None, vo_len: float, dest: Path,
            vo_end_by: float | None = None) -> dict:
    """ffmpeg: optional freeze-extend, card fade-in, VO over ducked native audio."""
    dur, _, _, has_audio = probe(video)
    tempo = min(MAX_TEMPO, max(1.0, vo_len / vo_target_s(dur))) if vo else 1.0
    vo_len = vo_len / tempo
    hook_end = min(2.0, dur * 0.3)  # let the opening hook play without VO...
    max_freeze = 1.0  # ...unless that would hold the last frame longer than this; then start earlier
    vo_start = max(0.5, min(max(hook_end, dur - vo_len - 0.4), dur + max_freeze - vo_len - 0.4)) if vo else 0.0
    if vo and vo_end_by is not None:  # the clip has its own dialogue later: finish the VO before it starts
        vo_start = max(0.3, min(vo_start, vo_end_by - vo_len - 0.2))
    total = max(dur, vo_start + vo_len + 0.4) if vo else dur
    pad = max(0.0, total - dur)
    card_t = max(0.0, total - CARD_S)

    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(video)]
    idx = 1
    card_i = vo_i = None
    if card:
        cmd += ["-loop", "1", "-t", f"{total:.3f}", "-i", str(card)]
        card_i, idx = idx, idx + 1
    if vo:
        cmd += ["-i", str(vo)]
        vo_i, idx = idx, idx + 1
    if not has_audio:
        cmd += ["-f", "lavfi", "-t", f"{total:.3f}", "-i", "anullsrc=r=44100:cl=stereo"]
        native = f"[{idx}:a]"
        idx += 1
    else:
        native = "[0:a]"

    f = [f"[0:v]tpad=stop_mode=clone:stop_duration={pad:.3f},format=yuv420p[v0]"]
    if card_i is not None:
        f.append(f"[{card_i}:v]format=rgba,fade=t=in:st={card_t:.3f}:d=0.35:alpha=1[c]")
        f.append(f"[v0][c]overlay=0:0:enable='gte(t,{card_t:.3f})'[v]")
    else:
        f.append("[v0]null[v]")
    if vo_i is not None:
        s, e = vo_start - 0.15, vo_start + vo_len + 0.15
        f.append(f"{native}aresample=44100,apad=whole_dur={total:.3f},"
                 f"volume=volume='if(between(t,{s:.3f},{e:.3f}),0.22,1)':eval=frame[a0]")
        # TTS comes back mono and at whatever level the voice/delivery gives: make it stereo and broadcast-loud
        f.append(f"[{vo_i}:a]aresample=44100,pan=stereo|c0=c0|c1=c0,loudnorm=I=-16:TP=-1.5:LRA=7,aresample=44100,"
                 f"atempo={tempo:.3f},adelay={int(vo_start * 1000)}:all=1,apad=whole_dur={total:.3f}[a1]")
        f.append("[a0][a1]amix=inputs=2:duration=longest:normalize=0,loudnorm=I=-14:TP=-1:LRA=11,"
                 "aresample=44100,alimiter=limit=0.95[a]")
    else:
        f.append(f"{native}aresample=44100,apad=whole_dur={total:.3f}[a]")

    cmd += ["-filter_complex", ";".join(f), "-map", "[v]", "-map", "[a]", "-t", f"{total:.3f}",
            "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(dest)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return {"duration_in": round(dur, 3), "duration_out": round(total, 3), "freeze_pad_s": round(pad, 3),
            "vo_start_s": round(vo_start, 3), "vo_tempo": round(tempo, 3), "vo_end_by_s": vo_end_by,
            "card_from_s": round(card_t, 3)}


def planned_vo_note(cand: PromptCandidate) -> str:
    """The creative plan's own spoken lines (e.g. a comedy setup or button), which the ad may depend on."""
    plan = cand.mode_plan or {}
    keys = ("voiceover_line", "setup", "turn", "button")
    lines = [f"  {k.replace('_', ' ')}: {plan[k]}" for k in keys if str(plan.get(k) or "").strip()]
    if not lines:
        return ""
    return ("\n# The ad's creative plan (written before rendering; mode: " + (cand.mode or "?") + ")\n"
            + "\n".join(lines) + "\n"
            "If the plan has a voice-over line (or the joke/idea depends on a spoken line in it), USE THAT LINE as the "
            "voiceover - shorten or merge it to fit the word limit, keeping the joke intact - instead of writing a new "
            "one. Only write your own line if the plan has none.\n")


async def plan_finish(brief: Brief, cand: PromptCandidate, last_frame: Path, duration: float, st,
                      context: str = "") -> FinishPlan:
    frame_url = await fal_client.upload_file_async(last_frame)
    prompt = PLAN_PROMPT.format(
        brief=brief.text, context=("\n" + context) if context else "", concept=cand.concept, prompt=cand.prompt,
        duration=duration,
        audio=" | ".join(sh["scene"].get("audio", "") for sh in cand.shots) or cand.scene.get("audio", "unknown"),
        dialogue_note=(f"\nThe last shot has its own spoken punchline from about {dialogue_start(cand, duration):.0f} s - "
                       f"the voice-over will play BEFORE it, so it must not repeat or step on that line."
                       if dialogue_start(cand, duration) is not None else ""), max_vo=vo_target_s(duration), max_words=vo_max_words(duration),
        voices=", ".join(f"{k} ({v})" for k, v in VOICES.items()), positions=", ".join(POSITIONS),
        plan_note=planned_vo_note(cand),
    )
    args = {"model": llm.DEFAULT_MODEL, "prompt": prompt, "image_urls": [frame_url], "reasoning": True, "max_tokens": 4000}
    res = await fal_client.subscribe_async(VISION, arguments=args, client_timeout=300)
    st.tool_call(VISION, args, {"output": res.get("output"), "usage": res.get("usage"), "error": res.get("error")})
    if res.get("error"):
        raise RuntimeError(res["error"])
    plan = FinishPlan.model_validate(llm.extract_json(res.get("output") or ""))
    if plan.voice not in VOICES:
        plan.voice = "Roger"
    cap = vo_max_words(duration) + 2
    plan.voiceover = " ".join(plan.voiceover.split()[:cap])
    plan.voiceover_spoken = " ".join((plan.voiceover_spoken or plan.voiceover).split()[: cap + 4]) if plan.voiceover else ""
    return plan


async def synthesize(plan: FinishPlan, dest: Path, st) -> float:
    delivery = "" if any(w in plan.delivery.lower() for w in ("whisper", "soft", "breath", "quiet")) else plan.delivery
    text = f"{delivery} {plan.voiceover_spoken or plan.voiceover}".strip()
    args = {"text": text, "voice": plan.voice, "output_format": "mp3_44100_128"}
    res = await fal_client.subscribe_async(TTS, arguments=args, client_timeout=300)
    url = (res.get("audio") or {}).get("url")
    if not url:
        raise RuntimeError(f"TTS returned no audio: {list(res)}")
    async with httpx.AsyncClient(timeout=120, follow_redirects=True) as c:
        r = await c.get(url)
        r.raise_for_status()
        dest.write_bytes(r.content)
    length = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(dest)],
        capture_output=True, text=True, check=True).stdout.strip())
    # usage.cost lets the spend ledger pick this up like LLM spend
    st.tool_call(TTS, args, {"audio_url": url, "seconds": length,
                             "usage": {"cost": round(len(text) * TTS_USD_PER_CHAR, 4), "estimated": True}})
    return length


async def finish(brief: Brief, cand: PromptCandidate, raw: Path, dest: Path, tracer: Tracer, *,
                 voiceover: bool = True, end_card: bool = True, context: str = "") -> Path:
    """Returns the finished video path, or `raw` unchanged if anything fails."""
    with tracer.step("finish", model=f"{VISION} + {TTS}", inputs={"video": str(raw), "prompt_id": cand.id,
                                                                  "voiceover": voiceover, "end_card": end_card}) as st:
        try:
            dur, w, h, _ = probe(raw)
            with tempfile.TemporaryDirectory() as td:
                tdp = Path(td)
                frame = tdp / "last.png"
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-sseof", "-0.15", "-i", str(raw), "-frames:v", "1",
                                str(frame)], check=True, capture_output=True)
                plan = await plan_finish(brief, cand, frame, dur, st, context=context)
                st.output(plan=plan.model_dump())
                vo_path, vo_len = None, 0.0
                if voiceover and plan.voiceover:
                    vo_path = dest.with_name(dest.stem + "_vo.mp3")
                    vo_len = await synthesize(plan, vo_path, st)
                card = None
                if end_card and plan.brand:
                    card = dest.with_name(dest.stem + "_card.png")
                    render_card(plan, w, h, card)
                timing = compose(raw, card, vo_path, vo_len, dest, vo_end_by=dialogue_start(cand, dur))
            st.output(timing=timing, finished=str(dest))
            say(f"6. finished: VO={plan.voiceover!r} ({plan.voice}) card={plan.brand!r}/{plan.tagline!r} @ {plan.position}")
            return dest
        except Exception as e:
            if isinstance(e, subprocess.CalledProcessError) and e.stderr:
                e = RuntimeError(f"{e.cmd[0]} failed: {str(e.stderr)[-600:]}")
            st.output(skipped=f"{type(e).__name__}: {e}")
            say(f"6. finishing failed, keeping raw clip: {type(e).__name__}: {e}")
            return raw
