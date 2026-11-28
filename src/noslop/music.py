"""Music for the finished ad (finishing step).

Shots are rendered without music (it would jump at every cut), so one track is made for the whole ad:
1. Music direction: an LLM acting as the ad's music supervisor picks a real genre and production style for the
   brand and tone (no cheesy, comedic or stock-corporate music unless the ad is a comedy) and a tempo that puts the
   cuts on bar lines.
2. ElevenLabs Music renders it from a composition plan whose sections match the edit: hook (shot 1), build, payoff,
   then a sting under the end card. Falls back to a plain prompt, then to Lyria 2.
Or `--music-file`: a track you supply (e.g. royalty-free), trimmed to the ad, starting where the music starts.
Prices from the fal model pages, 2026-11-28.
"""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import fal_client
import httpx
from pydantic import BaseModel

from . import llm
from .types import Brief, PromptCandidate

NO_VOCALS = "vocals, singing, lyrics, speech, choir"
CHEESE = ["cheesy", "stock corporate music", "ukulele whistling", "comedic mickey-mousing", "lo-fi hiss",
          "amateur mix", NO_VOCALS]


@dataclass(frozen=True)
class MusicModel:
    key: str
    endpoint: str
    note: str

    def cost(self, seconds: float) -> float:
        if self.key == "lyria":
            return 0.10 * math.ceil(max(seconds, 1) / 30)  # "$0.1 per 30 second"
        if self.key == "cassette":
            return 0.02 * math.ceil(seconds / 60)  # "$0.02 per output minute"
        return 0.60 * math.ceil(seconds / 60)  # "$0.6 per output audio minute ... rounded up"


MODELS = {
    "elevenlabs": MusicModel("elevenlabs", "fal-ai/elevenlabs/music",
                             "ElevenLabs Music with a section plan matched to the cuts, ~$0.60 per ad (default)"),
    "lyria": MusicModel("lyria", "fal-ai/lyria2", "Google Lyria 2, fixed 30 s clip, ~$0.10 per ad"),
    "cassette": MusicModel("cassette", "cassetteai/music-generator", "CassetteAI, ~$0.02 per ad"),
}


class MusicDirection(BaseModel):
    genre: str  # e.g. "minimal hip-hop"
    reference_feel: str = ""  # the kind of track a top agency would license, described (no artist names)
    bpm: int = 96
    key_mood: str = ""  # e.g. "D minor, determined"
    instruments: list[str] = []
    global_styles: list[str] = []
    avoid: list[str] = []
    sections: list[dict] = []  # [{"name", "styles": [...]}] one per section we ask for, in order


DIRECTION_PROMPT = """You are the music supervisor for a short video ad. Choose the music a top agency would put under
it - the kind of track you'd license for a national campaign for this brand, not generic stock music.

# Brief
{brief}
{context}
# The ad
Concept: {concept}
Mode: {mode}
The writer's music note (a starting point, often too literal - you may overrule it): {music_brief}
Edit: {edit}

# Rules
- Fit the BRAND and its audience first, then the ad's emotional arc. A sportswear brand might want a minimal hip-hop
  or drill beat, cinematic hybrid percussion or a driving electronic track; a design-led gadget might want playful
  synth-pop or minimal electronica; a food brand warm acoustic or soul. Pick what THIS brand would actually use.
- Never cheesy, comedic "mickey-mousing" (music imitating the action), whimsical ukulele/whistling or stock-corporate
  music, unless the ad is a comedy - and even then play it straight and stylish.
- Instrumental only. Polished, modern, professionally mixed. Make it start strong (no slow fade-in).
- Tempo: choose bpm from {bpm_options} (the first ones put every cut on a downbeat; the rest on a beat).

Return ONLY JSON:
{{"genre": "...", "reference_feel": "one sentence: what kind of track this is, no artist or song names",
  "bpm": <int>, "key_mood": "...", "instruments": ["3-6 instruments/sounds"],
  "global_styles": ["4-8 short style tags for the whole track, incl. genre, bpm, mix quality"],
  "avoid": ["3-6 things the track must not have"],
  "sections": [{sections_spec}]}}"""


def _sections_plan(shot_lens: list[float], total_s: float, hold_s: float) -> list[tuple[str, float, str]]:
    """(name, seconds, role) per music section, matched to the edit. ElevenLabs needs every section >= 3 s."""
    roles = ["hook: hits on the very first frame, instantly establishes the groove",
             "build: adds layers and energy", "payoff: the peak, fullest and most energetic"]
    out: list[list] = []
    t = 0.0
    for i, L in enumerate(shot_lens):
        role = roles[0] if i == 0 else roles[2] if i == len(shot_lens) - 1 else roles[1]
        out.append([f"shot {i + 1}", L, role])
        t += L
    outro = max(3.0, total_s - t + 1.2)  # starts ~1 s before the end card and covers its hold
    out[-1][1] = max(3.0, out[-1][1] - 1.2)
    out.append(["end card", outro, "outro: a confident final hit, then a short ringing tail under the end card"])
    merged: list[list] = []  # merge any section under 3 s into its neighbour
    for sec in out:
        if merged and sec[1] < 3.0:
            merged[-1][1] += sec[1]
        else:
            merged.append(sec)
    if merged[0][1] < 3.0 and len(merged) > 1:
        merged[1][1] += merged[0][1]
        merged = merged[1:]
    return [(n, s, r) for n, s, r in merged]


def _bpm_options(shot_len: float) -> list[int]:
    """Tempos that put the cuts on downbeats (whole bars per shot) first, then ones that put them on a beat."""
    bars = [round(240 * b / shot_len) for b in (2, 3) if 70 <= 240 * b / shot_len <= 160]
    beats = [round(60 * b / shot_len) for b in range(6, 14) if 70 <= 60 * b / shot_len <= 160]
    return list(dict.fromkeys(bars + beats)) or [96]


async def direct(brief: Brief, cand: PromptCandidate, context: str, shot_lens: list[float], plan: list, st,
                 model: str | None = None) -> MusicDirection:
    typical = sorted(shot_lens)[len(shot_lens) // 2] if shot_lens else 5.0
    edit = ", ".join(f"{n} {s:.1f}s ({r.split(':')[0]})" for n, s, r in plan)
    spec = ", ".join('{"name": "' + n + '", "styles": ["2-4 tags for this section"]}' for n, _, _ in plan)
    prompt = DIRECTION_PROMPT.format(brief=brief.text, context=("\n" + context) if context else "",
                                     concept=cand.concept, mode=cand.mode or "-", music_brief=cand.music_brief or "-",
                                     edit=edit, bpm_options=_bpm_options(typical), sections_spec=spec)
    raw = await llm.complete_json(prompt, model=model, step=st, label="music-direction", max_tokens=3000)
    return MusicDirection.model_validate(raw)


def _composition_plan(d: MusicDirection, plan: list) -> dict:
    sections = []
    for i, (name, secs, role) in enumerate(plan):
        styles = (d.sections[i].get("styles") if i < len(d.sections) and isinstance(d.sections[i], dict) else None) or []
        sections.append({"section_name": name[:100], "positive_local_styles": [str(s) for s in styles][:6] + [role],
                         "negative_local_styles": ["silence", "fade-in"] if i == 0 else [],
                         "duration_ms": int(round(secs * 1000)), "lines": []})
    glob = list(dict.fromkeys([d.genre, f"{d.bpm} bpm", *d.global_styles, *d.instruments[:4],
                               "instrumental", "polished commercial mix"]))
    return {"positive_global_styles": [g for g in glob if g][:12],
            "negative_global_styles": list(dict.fromkeys([*d.avoid, *CHEESE]))[:12],
            "sections": sections}


def _prompt_text(d: MusicDirection, seconds: float) -> str:
    return (f"Instrumental {d.genre} at {d.bpm} BPM for a {seconds:.0f}-second ad. {d.reference_feel} "
            f"{d.key_mood}. Instruments: {', '.join(d.instruments)}. Starts strong on the first beat, builds, peaks "
            f"near the end, ends on a clean final hit. Polished, modern commercial mix. No vocals.")


async def _fetch(url: str, dest: Path) -> Path:
    async with httpx.AsyncClient(timeout=120, follow_redirects=True) as c:
        r = await c.get(url)
        r.raise_for_status()
    raw = dest.with_suffix(".src")
    raw.write_bytes(r.content)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-ac", "2", "-ar", "44100", str(dest)],
                   check=True, capture_output=True)
    raw.unlink(missing_ok=True)
    return dest


async def _call(m: MusicModel, args: dict, seconds: float, dest: Path, st) -> Path:
    res = await fal_client.subscribe_async(m.endpoint, arguments=args, client_timeout=300)
    url = ((res.get("audio") or res.get("audio_file") or {}) if isinstance(res, dict) else {}).get("url")
    if not url:
        raise RuntimeError(f"{m.endpoint} returned no audio: {list(res)}")
    st.tool_call(m.endpoint, args, {"audio_url": url, "usage": {"cost": round(m.cost(seconds), 4), "estimated": True}})
    return await _fetch(url, dest)


async def generate(model_key: str, brief: Brief, cand: PromptCandidate, video_s: float, hold_s: float, dest: Path,
                   st, context: str = "") -> Path:
    """Music for a clip of `video_s` seconds plus the end-card hold. Tries the chosen model, then cheaper ones."""
    scale = video_s / (cand.shots[-1]["t1"] or video_s) if cand.shots else 1.0
    shot_lens = [(sh["t1"] - sh["t0"]) * scale for sh in cand.shots] or [video_s]
    total = video_s + hold_s + 1.0
    plan = _sections_plan(shot_lens, total, hold_s)
    try:
        d = await direct(brief, cand, context, shot_lens, plan, st)
    except Exception as e:  # direction is an upgrade, not a requirement
        st.output(music_direction_failed=f"{type(e).__name__}: {e}")
        d = MusicDirection(genre="modern cinematic electronic", bpm=_bpm_options(5.0)[0],
                           instruments=["punchy drums", "deep bass", "synth pulse"])
    st.output(music_direction=d.model_dump(), music_sections=[(n, round(s, 2)) for n, s, _ in plan])
    secs = sum(s for _, s, _ in plan)
    order = [model_key] + [k for k in ("lyria",) if k != model_key]
    last: Exception | None = None
    for key in order:
        m = MODELS[key]
        attempts = []
        if key == "elevenlabs":
            attempts = [{"composition_plan": _composition_plan(d, plan), "respect_sections_durations": True,
                         "output_format": "mp3_44100_128"},
                        {"prompt": _prompt_text(d, secs), "music_length_ms": int(secs * 1000), "force_instrumental": True,
                         "output_format": "mp3_44100_128"}]
        elif key == "lyria":
            attempts = [{"prompt": _prompt_text(d, secs), "negative_prompt": ", ".join(CHEESE)}]
        else:
            attempts = [{"prompt": _prompt_text(d, secs), "duration": int(math.ceil(secs))}]
        for args in attempts:
            try:
                return await _call(m, args, secs, dest, st)
            except Exception as e:
                last = e
                st.output(**{f"music_{key}_failed": f"{type(e).__name__}: {str(e)[:300]}"})
    raise last or RuntimeError("no music model worked")


def prepare_file(src: Path, dest: Path) -> Path:
    """A supplied track: stereo 44.1k, leading silence removed so it starts on the music."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af",
                    "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.05", "-ac", "2", "-ar", "44100",
                    str(dest)], check=True, capture_output=True)
    return dest
