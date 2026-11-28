"""Thin wrapper around the Anthropic API (`pip install anthropic`, set ANTHROPIC_API_KEY)."""
from __future__ import annotations

import base64
import json
import os
import re
import time
from pathlib import Path

ANALYSIS_MODEL = os.environ.get("TASTE_ANALYSIS_MODEL", "claude-sonnet-5-5")
SYNTH_MODEL = os.environ.get("TASTE_SYNTH_MODEL", "claude-opus-5-5")

_client = None


def client():
    global _client
    if _client is None:
        import anthropic
        _client = anthropic.Anthropic()
    return _client


def image_block_from_file(path: str) -> dict:
    data = base64.standard_b64encode(Path(path).read_bytes()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}


def image_block_from_url(url: str) -> dict:
    return {"type": "image", "source": {"type": "url", "url": url}}


def ask_json(prompt: str, images: list[dict] | None = None, model: str = ANALYSIS_MODEL,
             max_tokens: int = 2000, system: str | None = None, retries: int = 3) -> dict:
    content = [*(images or []), {"type": "text", "text": prompt}]
    last_err = None
    for attempt in range(retries):
        try:
            kwargs = dict(model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": content}])
            if system:
                kwargs["system"] = system
            resp = client().messages.create(**kwargs)
            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
            return parse_json(text)
        except Exception as e:  # rate limits, bad image URL, malformed JSON
            last_err = e
            if images and "image" in str(e).lower():
                content = [{"type": "text", "text": prompt}]  # retry without images
            time.sleep(2 ** attempt)
    raise RuntimeError(f"LLM call failed after {retries} tries: {last_err}")


def parse_json(text: str) -> dict:
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in response")
    return json.loads(text[start:end + 1])
