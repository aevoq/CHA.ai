"""Stage 6: finish the winning clip into an ad - voice-over (A) + end card (D).

last frame + brief + concept -> vision LLM decides: VO line (or none), voice, brand
name, tagline, where the card goes (the prompt reserved negative space) and text
colour -> ElevenLabs v3 TTS -> Pillow renders the card -> ffmpeg mixes VO over the
ducked native audio and fades the card in over the last ~2 s (freezing the last
frame if the VO needs more time).

Runs on one video per brief, so it costs cents. Any failure keeps the raw clip.
"""

from __future__ import annotations

import asyncio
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
from . import music as music_mod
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
HOLD_S = 1.8  # end card: the last frame is frozen, blurred and darkened, and held this long after the clip
CARD_LEAD_S = 0.25  # the blur starts this long before the clip ends, so the move into the card feels intended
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
5. tagline: 3-6 words. It is the big line on the end card (the brand sits under it), so it is the last thing
   viewers read. It must name what the viewer SAW happen in the clip - never claim a choice, motive or result the
   shots don't show. Must not repeat the voiceover verbatim. Write an ORIGINAL line for this ad: never the brand's
   existing slogan or a famous campaign line, and nothing from the banned obvious ideas above.

Return ONLY JSON with keys: voiceover, voiceover_spoken, delivery, voice, brand, tagline, reason"""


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


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, max_w: int) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if cur and draw.textlength(trial, font=font) > max_w:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    return lines + ([cur] if cur else [])


def prepare_logo(path: Path | None) -> Image.Image | None:
    """The brand logo cut out for the dark end card: plain background keyed out, cropped, and a one-colour mark
    turned white. None if there's no file or it isn't a clean logo on a plain background."""
    if not path or not Path(path).is_file():
        return None
    try:
        src = Image.open(path)
        if src.mode in ("RGBA", "LA", "P") and src.convert("RGBA").getextrema()[3][0] < 250:
            # transparent corners (rounded app icons): flatten onto the icon's own edge colour, not black
            rgba = src.convert("RGBA")
            edge = rgba.getpixel((rgba.width // 2, min(3, rgba.height - 1)))
            base = Image.new("RGBA", rgba.size, edge[:3] + (255,) if edge[3] > 200 else (255, 255, 255, 255))
            im = Image.alpha_composite(base, rgba).convert("RGB")
        else:
            im = src.convert("RGB")
    except Exception:
        return None
    im.thumbnail((1600, 1600))
    w, h = im.size
    px = im.load()
    border = [px[x, y] for x in range(0, w, max(1, w // 64)) for y in (0, h - 1)] + \
             [px[x, y] for y in range(0, h, max(1, h // 64)) for x in (0, w - 1)]
    bg = tuple(sorted(c[i] for c in border)[len(border) // 2] for i in range(3))
    spread = max(abs(c[i] - bg[i]) for c in border for i in range(3))
    if spread > 60:  # busy border: a photo, not a logo on a plain background
        return None
    alpha = Image.new("L", (w, h))
    a = alpha.load()
    for y in range(h):
        for x in range(w):
            r, g, b = px[x, y]
            d = ((r - bg[0]) ** 2 + (g - bg[1]) ** 2 + (b - bg[2]) ** 2) ** 0.5
            a[x, y] = max(0, min(255, int((d - 40) * 255 / 60)))
    box = alpha.getbbox()
    if not box:
        return None
    rgba = im.copy()
    rgba.putalpha(alpha)
    rgba = rgba.crop(box)
    # one-colour mark (most logos): draw it white; a multi-colour logo keeps its colours
    opaque = [c for c, al in zip(rgba.convert("RGB").getdata(), rgba.getchannel("A").getdata()) if al > 200]
    if opaque:
        hsv = Image.new("RGB", (len(opaque), 1))
        hsv.putdata(opaque)
        sat = sum(pv[1] for pv in hsv.convert("HSV").getdata()) / len(opaque)
        if sat < 80:
            white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            white.putalpha(rgba.getchannel("A"))
            rgba = white
    return rgba


def render_card(plan: FinishPlan, w: int, h: int, dest: Path, logo: Path | list[Path] | None = None) -> None:
    """Transparent full-frame PNG: the tagline large in bold condensed type, centred, with the brand's logo under it
    (or the brand in spaced capitals when there's no clean logo). It sits over a blurred, darkened freeze of the
    last frame (done in compose), so it never has to fight the picture or land on a face."""
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    max_w = int(w * 0.84)
    tagline = plan.tagline.strip()
    brand = plan.brand.strip().upper()
    # tagline: as big as fits in at most 3 lines
    tag_px = int(min(w, h) * (0.13 if h > w else 0.095))
    while True:
        tag_f = _font(tag_px, "Condensed Black")
        tag_lines = _wrap(draw, tagline, tag_f, max_w) if tagline else []
        if len(tag_lines) > 1:  # balance the lines: narrowest width that keeps the same line count (no orphans)
            bw = max_w
            while bw > max_w * 0.4 and len(_wrap(draw, tagline, tag_f, int(bw * 0.95))) == len(tag_lines):
                bw = int(bw * 0.95)
            tag_lines = _wrap(draw, tagline, tag_f, bw)
        if (len(tag_lines) <= 3 and all(draw.textlength(ln, font=tag_f) <= max_w for ln in tag_lines)) or tag_px <= 18:
            break
        tag_px = int(tag_px * 0.92)
    brand_px = max(14, int((tag_px if tagline else min(w, h) * 0.16) * 0.64))
    while True:  # spaced capitals: shrink until a long name (e.g. TEENAGE ENGINEERING) fits the width
        brand_f = _font(brand_px, "Condensed Bold")
        track = int(brand_px * 0.28)  # letter-spacing for the brand line
        brand_w = sum(draw.textlength(ch, font=brand_f) for ch in brand) + track * max(0, len(brand) - 1)
        if brand_w <= max_w or brand_px <= 12:
            break
        brand_px = int(brand_px * 0.92)

    line_h = int(tag_px * 1.02)
    rule_gap = int(tag_px * 0.45)
    asc, desc = tag_f.getmetrics()
    mark, used = None, None
    for cand in ([logo] if isinstance(logo, (str, Path)) else (logo or [])):
        mark = prepare_logo(cand)
        if mark is not None:
            used = Path(cand)
            break
    # an app icon / symbol isn't recognisable on its own: the brand name goes under it. Only a brand mark the
    # vision model picked as the logo (logo.*, e.g. the Swoosh) that is wide like a wordmark stands alone.
    name_too = mark is not None and bool(brand) and (used.stem == "icon" or mark.width / max(1, mark.height) < 1.8)
    if mark is not None:  # logo sized by height, capped in width
        lh = int((tag_px if tagline else min(w, h) * 0.16) * 1.15)
        lw = int(mark.width * lh / mark.height)
        if lw > w * 0.42:
            lw, lh = int(w * 0.42), int(mark.height * w * 0.42 / mark.width)
        mark = mark.resize((max(1, lw), max(1, lh)), Image.LANCZOS)
    if mark is not None and name_too:  # icon + name: a smaller icon so the pair stays balanced
        mark = mark.resize((max(1, int(mark.width * 0.8)), max(1, int(mark.height * 0.8))), Image.LANCZOS)
    brand_block_h = ((mark.height + (int(rule_gap * 0.8) + sum(brand_f.getmetrics()) if name_too else 0))
                     if mark is not None else sum(brand_f.getmetrics())) if (brand or mark) else 0
    block_h = (len(tag_lines) * line_h - (line_h - asc - desc) if tag_lines else 0) \
        + ((rule_gap * 2 if mark is None else int(rule_gap * 1.6)) + brand_block_h if brand_block_h else 0)
    y = (h - block_h) // 2 - int(h * 0.02)
    white = (255, 255, 255, 255)
    for ln in tag_lines:
        lw = draw.textlength(ln, font=tag_f)
        draw.text(((w - lw) / 2, y), ln, font=tag_f, fill=white)
        y += line_h
    if mark is not None:
        if tag_lines:
            y += int(rule_gap * 1.6) - (line_h - asc - desc)
        img.alpha_composite(mark, ((w - mark.width) // 2, int(y)))
        if name_too:
            y += mark.height + int(rule_gap * 0.8)
            x = (w - brand_w) / 2
            for ch in brand:
                draw.text((x, y), ch, font=brand_f, fill=white)
                x += draw.textlength(ch, font=brand_f) + track
    elif brand:
        if tag_lines:
            y += rule_gap - (line_h - asc - desc)
            rw = max(int(brand_w * 0.6), int(w * 0.12))  # a short rule between line and brand
            draw.rectangle(((w - rw) // 2, y, (w + rw) // 2, y + max(2, h // 400)), fill=(255, 255, 255, 200))
            y += rule_gap
        x = (w - brand_w) / 2
        for ch in brand:
            draw.text((x, y), ch, font=brand_f, fill=white)
            x += draw.textlength(ch, font=brand_f) + track
    img.save(dest)


def compose(video: Path, card: Path | None, vo: Path | None, vo_len: float, dest: Path,
            vo_end_by: float | None = None, music: Path | None = None, music_lead: bool = False) -> dict:
    """ffmpeg: optional freeze-extend, card fade-in, VO over ducked native audio."""
    dur, _, _, has_audio = probe(video)
    tempo = min(MAX_TEMPO, max(1.0, vo_len / vo_target_s(dur))) if vo else 1.0
    vo_len = vo_len / tempo
    hook_end = min(2.0, dur * 0.3)  # let the opening hook play without VO...
    max_freeze = 1.0  # ...unless that would hold the last frame longer than this; then start earlier
    vo_start = max(0.5, min(max(hook_end, dur - vo_len - 0.4), dur + max_freeze - vo_len - 0.4)) if vo else 0.0
    if vo and vo_end_by is not None:  # the clip has its own dialogue later: finish the VO before it starts
        vo_start = max(0.3, min(vo_start, vo_end_by - vo_len - 0.2))
    body = max(dur, vo_start + vo_len + 0.4) if vo else dur  # the clip (+ a short freeze if the VO runs long)
    total = body + (HOLD_S if card else 0.0)
    pad = max(0.0, total - dur)
    card_t = max(0.0, body - CARD_LEAD_S)

    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(video)]
    idx = 1
    card_i = vo_i = None
    if card:
        cmd += ["-loop", "1", "-t", f"{total:.3f}", "-i", str(card)]
        card_i, idx = idx, idx + 1
    if vo:
        cmd += ["-i", str(vo)]
        vo_i, idx = idx, idx + 1
    mus_i = None
    if music:
        cmd += ["-i", str(music)]
        mus_i, idx = idx, idx + 1
    if not has_audio:
        cmd += ["-f", "lavfi", "-t", f"{total:.3f}", "-i", "anullsrc=r=44100:cl=stereo"]
        native = f"[{idx}:a]"
        idx += 1
    else:
        native = "[0:a]"

    f = [f"[0:v]tpad=stop_mode=clone:stop_duration={pad:.3f},format=yuv420p[v0]"]
    if card_i is not None:
        # end card: blur + darken the (frozen) last frame, then the type fades in on top
        f.append("[v0]split=2[vb][vx]")
        f.append(f"[vx]boxblur=luma_radius=24:luma_power=2:chroma_radius=12,lutyuv=y=val*0.32,eq=saturation=0.6,"
                 f"format=rgba,fade=t=in:st={card_t:.3f}:d=0.45:alpha=1[vd]")
        f.append(f"[vb][vd]overlay=0:0:enable='gte(t,{card_t:.3f})',format=yuv420p[v1]")
        f.append(f"[{card_i}:v]format=rgba,fade=t=in:st={card_t + 0.2:.3f}:d=0.4:alpha=1[c]")
        f.append(f"[v1][c]overlay=0:0:enable='gte(t,{card_t:.3f})'[v]")
    else:
        f.append("[v0]null[v]")
    # audio: native SFX (+ VO on top, + music bed underneath); native and music duck while the VO speaks
    s0, e0 = (vo_start - 0.15, vo_start + vo_len + 0.15) if vo_i is not None else (-1.0, -1.0)
    duck = f"if(between(t,{s0:.3f},{e0:.3f}),{{low}},1)"
    f.append(f"{native}aresample=44100,apad=whole_dur={total:.3f},"
             f"volume=volume='{duck.format(low=0.22)}':eval=frame[a0]")
    mix = ["[a0]"]
    if vo_i is not None:
        # TTS comes back mono and at whatever level the voice/delivery gives: make it stereo and broadcast-loud
        f.append(f"[{vo_i}:a]aresample=44100,pan=stereo|c0=c0|c1=c0,loudnorm=I=-16:TP=-1.5:LRA=7,aresample=44100,"
                 f"atempo={tempo:.3f},adelay={int(vo_start * 1000)}:all=1,apad=whole_dur={total:.3f}[a1]")
        mix.append("[a1]")
    if mus_i is not None:
        # a real music track: up front with the SFX, down under the VO, up a little on the end card
        f.append(f"[{mus_i}:a]aresample=44100,atrim=0:{total:.3f},asetpts=PTS-STARTPTS,loudnorm=I={-14 if music_lead else -17}:TP=-2:LRA=11,"
                 f"aresample=44100,afade=t=in:d=0.05,apad=whole_dur={total:.3f},"
                 f"volume=volume='if(gte(t,{card_t:.3f}),1.25,{duck.format(low=0.4)})':eval=frame[am]")
        mix.append("[am]")
    if len(mix) > 1:
        f.append(f"{''.join(mix)}amix=inputs={len(mix)}:duration=longest:normalize=0,loudnorm=I=-14:TP=-1:LRA=11,"
                 f"aresample=44100,alimiter=limit=0.95,afade=t=out:st={max(0.0, total - 1.0):.3f}:d=1.0[a]")
    else:
        f.append(f"[a0]afade=t=out:st={max(0.0, total - 1.0):.3f}:d=1.0[a]")

    cmd += ["-filter_complex", ";".join(f), "-map", "[v]", "-map", "[a]", "-t", f"{total:.3f}",
            "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(dest)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return {"duration_in": round(dur, 3), "duration_out": round(total, 3), "freeze_pad_s": round(pad, 3),
            "vo_start_s": round(vo_start, 3), "vo_tempo": round(tempo, 3), "vo_end_by_s": vo_end_by,
            "card_from_s": round(card_t, 3), "music": bool(music), "music_lead": music_lead}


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
    frame_url = await llm.with_retry(lambda: fal_client.upload_file_async(last_frame))
    prompt = PLAN_PROMPT.format(
        brief=brief.text, context=("\n" + context) if context else "", concept=cand.concept, prompt=cand.prompt,
        duration=duration,
        audio=" | ".join(sh["scene"].get("audio", "") for sh in cand.shots) or cand.scene.get("audio", "unknown"),
        dialogue_note=(f"\nThe last shot has its own spoken punchline from about {dialogue_start(cand, duration):.0f} s - "
                       f"the voice-over will play BEFORE it, so it must not repeat or step on that line."
                       if dialogue_start(cand, duration) is not None else ""), max_vo=vo_target_s(duration), max_words=vo_max_words(duration),
        voices=", ".join(f"{k} ({v})" for k, v in VOICES.items()),
        plan_note=planned_vo_note(cand),
    )
    args = {"model": llm.DEFAULT_MODEL, "prompt": prompt, "image_urls": [frame_url], "reasoning": True, "max_tokens": 4000}
    res = await llm.with_retry(lambda: fal_client.subscribe_async(VISION, arguments=args, client_timeout=300))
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
    res = await llm.with_retry(lambda: fal_client.subscribe_async(TTS, arguments=args, client_timeout=300))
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


async def _music(model: str, d, sections: list, dest: Path, st,
                 music_file: Path | None = None) -> tuple[Path | None, bool]:
    """(track, sung). Never raises: music is a nice-to-have."""
    try:
        if music_file:
            st.output(music_file=str(music_file))
            return music_mod.prepare_file(music_file, dest), False
        return await music_mod.render(model, d, sections, dest, st)
    except Exception as e:
        st.output(music_skipped=f"{type(e).__name__}: {e}")
        say(f"   music failed, continuing without: {type(e).__name__}: {e}")
        return None, False


async def finish(brief: Brief, cand: PromptCandidate, raw: Path, dest: Path, tracer: Tracer, *,
                 voiceover: bool = True, end_card: bool = True, context: str = "",
                 music: str | None = "elevenlabs", music_file: Path | None = None, vocals: str = "auto",
                 logo: Path | list[Path] | None = None) -> Path:
    """Returns the finished video path, or `raw` unchanged if anything fails.

    plan (VO line, tagline, brand) -> music direction (may choose a SUNG JINGLE built on the tagline) ->
    music render alongside the TTS. A sung jingle replaces the spoken voice-over; if only an instrumental
    fallback renders, the voice-over is made after all."""
    with tracer.step("finish", model=f"{VISION} + {TTS}", inputs={"video": str(raw), "prompt_id": cand.id,
                                                                  "voiceover": voiceover, "end_card": end_card,
                                                                  "music": music, "vocals": vocals}) as st:
        music_task = None
        try:
            dur, w, h, _ = probe(raw)
            with tempfile.TemporaryDirectory() as td:
                tdp = Path(td)
                frame = tdp / "last.png"
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-sseof", "-0.15", "-i", str(raw), "-frames:v", "1",
                                str(frame)], check=True, capture_output=True)
                plan = await plan_finish(brief, cand, frame, dur, st, context=context)
                st.output(plan=plan.model_dump())
                d = sections = None
                if music and not music_file:
                    d, sections = await music_mod.prepare(brief, cand, dur, HOLD_S, st, context=context,
                                                          tagline=plan.tagline, brand=plan.brand,
                                                          vocals=vocals)
                wants_sung = bool(d and d.vocals)
                music_dest = dest.with_name(dest.stem + "_music.wav")
                if music or music_file:
                    music_task = asyncio.create_task(_music(music, d, sections, music_dest, st, music_file=music_file))

                async def voice() -> tuple[Path | None, float]:
                    if not (voiceover and plan.voiceover):
                        return None, 0.0
                    path = dest.with_name(dest.stem + "_vo.mp3")
                    return path, await synthesize(plan, path, st)

                vo_task = asyncio.create_task(voice()) if not wants_sung else None
                card = None
                if end_card and plan.brand:
                    card = dest.with_name(dest.stem + "_card.png")
                    render_card(plan, w, h, card, logo=logo)
                music_path, sung = (await music_task) if music_task else (None, False)
                if vo_task is None and not sung:  # the sung version didn't render: fall back to the spoken line
                    vo_task = asyncio.create_task(voice())
                vo_path, vo_len = (await vo_task) if vo_task else (None, 0.0)
                timing = compose(raw, card, vo_path, vo_len, dest, vo_end_by=dialogue_start(cand, dur),
                                 music=music_path, music_lead=sung)
            st.output(timing=timing, finished=str(dest), sung_jingle=sung, hook_lyric=d.hook_lyric if d and sung else "")
            what = (f"sung jingle {d.hook_lyric!r}" if sung else f"VO={plan.voiceover!r} ({plan.voice})") if d or vo_path \
                else "no VO"
            say(f"6. finished: {what}; card={plan.tagline!r} / {plan.brand!r}"
                f"{' + music (' + (music_file.name if music_file else music) + ')' if timing.get('music') else ''}")
            return dest
        except Exception as e:
            if music_task and not music_task.done():
                music_task.cancel()
            if isinstance(e, subprocess.CalledProcessError) and e.stderr:
                e = RuntimeError(f"{e.cmd[0]} failed: {str(e.stderr)[-600:]}")
            st.output(skipped=f"{type(e).__name__}: {e}")
            say(f"6. finishing failed, keeping raw clip: {type(e).__name__}: {e}")
            return raw
