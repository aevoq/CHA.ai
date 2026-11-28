"""Music bed for the finished ad (finishing step).

Shots are rendered without music (it would jump at every cut), which left near-silent gaps between sound effects.
One instrumental track is generated for the whole ad and mixed under the native audio and the voice-over.
Prices from the fal model pages, 2026-11-28.
"""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import fal_client
import httpx

from .types import PromptCandidate

NO_VOCALS = "vocals, singing, lyrics, speech, choir"


@dataclass(frozen=True)
class MusicModel:
    key: str
    endpoint: str
    note: str

    def args(self, prompt: str, seconds: float) -> dict:
        if self.key == "lyria":  # fixed ~30 s clip, trimmed in the mix
            return {"prompt": prompt, "negative_prompt": f"{NO_VOCALS}, low quality"}
        if self.key == "cassette":
            return {"prompt": prompt, "duration": int(math.ceil(seconds))}
        return {"prompt": prompt, "music_length_ms": int(math.ceil(seconds * 1000)), "force_instrumental": True,
                "output_format": "mp3_44100_128"}

    def cost(self, seconds: float) -> float:
        if self.key == "lyria":
            return 0.10 * math.ceil(max(seconds, 1) / 30)  # "$0.1 per 30 second"
        if self.key == "cassette":
            return 0.02 * math.ceil(seconds / 60)  # "$0.02 per output minute"
        return 0.60 * math.ceil(seconds / 60)  # "$0.6 per output audio minute ... rounded up"


MODELS = {
    "lyria": MusicModel("lyria", "fal-ai/lyria2", "Google Lyria 2, ~$0.10 per ad (default)"),
    "cassette": MusicModel("cassette", "cassetteai/music-generator", "CassetteAI, ~$0.02 per ad"),
    "elevenlabs": MusicModel("elevenlabs", "fal-ai/elevenlabs/music", "ElevenLabs Music, ~$0.60 per ad"),
}


def music_prompt(cand: PromptCandidate, seconds: float) -> str:
    brief = cand.music_brief.strip() or f"A score for this ad: {cand.concept}"
    cuts = [sh["t0"] for sh in cand.shots[1:]] if cand.shots else []
    shape = (f" Clear accents or a change of energy at about {', '.join(f'{t}s' for t in cuts)} (the cuts)."
             if cuts else "")
    return (f"Instrumental music for a {seconds:.0f}-second video ad. {brief}.{shape} Starts immediately with no long "
            f"intro, builds to a confident peak near the end, ends cleanly. No vocals, no singing.")


async def generate(model_key: str, cand: PromptCandidate, seconds: float, dest: Path, st) -> Path:
    m = MODELS[model_key]
    prompt = music_prompt(cand, seconds)
    args = m.args(prompt, seconds)
    res = await fal_client.subscribe_async(m.endpoint, arguments=args, client_timeout=300)
    url = ((res.get("audio") or res.get("audio_file") or {}) if isinstance(res, dict) else {}).get("url")
    if not url:
        raise RuntimeError(f"{m.endpoint} returned no audio: {list(res)}")
    async with httpx.AsyncClient(timeout=120, follow_redirects=True) as c:
        r = await c.get(url)
        r.raise_for_status()
    raw = dest.with_suffix(".src")
    raw.write_bytes(r.content)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-ac", "2", "-ar", "44100", str(dest)],
                   check=True, capture_output=True)
    raw.unlink(missing_ok=True)
    st.tool_call(m.endpoint, args, {"audio_url": url, "usage": {"cost": round(m.cost(seconds), 4), "estimated": True}})
    return dest
