"""LLM wrapper. Two backends, picked automatically from .env:

  FAL_KEY            -> Claude via fal's OpenRouter endpoint (OpenAI-compatible chat API)
  ANTHROPIC_API_KEY  -> Claude via the Anthropic API directly (`pip install anthropic`)

If both are set, Anthropic is used. Override models in .env with
TASTE_ANALYSIS_MODEL / TASTE_SYNTH_MODEL.
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
from pathlib import Path

import requests

FAL_URL = "https://fal.run/openrouter/router/openai/v1/chat/completions"


def backend() -> str:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.environ.get("FAL_KEY"):
        return "fal"
    raise SystemExit("Set FAL_KEY or ANTHROPIC_API_KEY in taste_miner/.env")


def _default_models() -> tuple[str, str]:
    if backend() == "fal":
        return "anthropic/claude-sonnet-5", "anthropic/claude-opus-5.5"
    return "claude-sonnet-5-5", "claude-opus-5-5"


def analysis_model() -> str:
    return os.environ.get("TASTE_ANALYSIS_MODEL") or _default_models()[0]


def synth_model() -> str:
    return os.environ.get("TASTE_SYNTH_MODEL") or _default_models()[1]


# Images are kept in a neutral form and converted for whichever backend is used.
def image_block_from_file(path: str) -> dict:
    return {"b64": base64.standard_b64encode(Path(path).read_bytes()).decode(), "media_type": "image/jpeg"}


def image_block_from_url(url: str) -> dict:
    return {"url": url}


def _call_fal(prompt: str, images: list[dict], model: str, max_tokens: int, system: str | None,
              image_as_string: bool = False) -> str:
    parts = []
    for im in images:
        url = im.get("url") or f"data:{im['media_type']};base64,{im['b64']}"
        parts.append({"type": "image_url", "image_url": url if image_as_string else {"url": url}})
    parts.append({"type": "text", "text": prompt})
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": parts}]
    r = requests.post(FAL_URL, timeout=600,
                      headers={"Authorization": f"Key {os.environ['FAL_KEY']}", "Content-Type": "application/json"},
                      json={"model": model, "messages": messages, "max_tokens": max_tokens})
    if r.status_code in (400, 422) and images and not image_as_string:
        # some routes want the plain-string image_url form
        return _call_fal(prompt, images, model, max_tokens, system, image_as_string=True)
    if not r.ok:
        raise RuntimeError(f"fal {r.status_code}: {r.text[:300]}")
    choice = r.json()["choices"][0]
    return choice["message"]["content"], choice.get("finish_reason")


_anthropic = None


def _call_anthropic(prompt: str, images: list[dict], model: str, max_tokens: int, system: str | None) -> str:
    global _anthropic
    if _anthropic is None:
        import anthropic
        _anthropic = anthropic.Anthropic()
    blocks = []
    for im in images:
        src = ({"type": "url", "url": im["url"]} if "url" in im
               else {"type": "base64", "media_type": im["media_type"], "data": im["b64"]})
        blocks.append({"type": "image", "source": src})
    blocks.append({"type": "text", "text": prompt})
    kwargs = dict(model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": blocks}])
    if system:
        kwargs["system"] = system
    resp = _anthropic.messages.create(**kwargs)
    return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text"), resp.stop_reason


class BadJSON(Exception):
    pass


REPAIR_PROMPT = """The text below was meant to be ONE valid JSON object but it fails to parse ({err}).
Return ONLY the corrected JSON object, nothing else. Keep all content. Fix quoting/escaping/commas.
If it is cut off at the end, close it cleanly and drop the incomplete last item.

TEXT:
{text}"""


def ask_json(prompt: str, images: list[dict] | None = None, model: str | None = None,
             max_tokens: int = 2000, system: str | None = None, retries: int = 3,
             raw_path: Path | None = None) -> dict:
    """Call the model and parse a JSON object. Network/rate-limit errors are retried.
    A reply that isn't valid JSON is NOT re-generated (that costs a full call again);
    instead a cheaper model repairs the text."""
    model = model or analysis_model()
    images = list(images or [])
    call = _call_fal if backend() == "fal" else _call_anthropic
    last_err = None
    for attempt in range(retries):
        try:
            text, finish = call(prompt, images, model, max_tokens, system)
        except Exception as e:  # rate limits, unreachable image URL, timeouts
            last_err = e
            if images and "image" in str(e).lower():
                images = []  # retry text-only
            time.sleep(5 * (attempt + 1))
            continue
        if raw_path:
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_text(text)
        try:
            return parse_json(text)
        except ValueError as e:
            if finish in ("length", "max_tokens"):
                print(f"  ! reply was cut off at max_tokens={max_tokens}; repairing what arrived")
            return _repair(text, e, max_tokens, call, raw_path)
    raise RuntimeError(f"LLM call failed after {retries} tries: {last_err}")


def _repair(text: str, err: Exception, max_tokens: int, call, raw_path: Path | None) -> dict:
    for attempt in range(2):
        try:
            fixed, _ = call(REPAIR_PROMPT.format(err=err, text=text), [], analysis_model(), max_tokens, None)
            return parse_json(fixed)
        except Exception as e:
            err = e
            time.sleep(5)
    where = f" Raw reply saved to {raw_path}." if raw_path else ""
    raise RuntimeError(f"Reply wasn't valid JSON and repair failed: {err}.{where}")


def parse_json(text: str) -> dict:
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in response")
    chunk = text[start:end + 1]
    try:
        return json.loads(chunk)
    except json.JSONDecodeError:
        # common small slip: trailing commas before } or ]
        return json.loads(re.sub(r",\s*([}\]])", r"\1", chunk))