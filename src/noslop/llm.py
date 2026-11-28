"""LLM calls via fal's OpenRouter endpoint, so FAL_KEY covers everything.

Every call is recorded on the given trace step (prompt, model, output, cost).
"""

from __future__ import annotations

import asyncio

import json
import os
import re
from typing import Any

import fal_client

from .trace import Step

ROUTER = "openrouter/router"
DEFAULT_MODEL = os.environ.get("NOSLOP_LLM_MODEL", "anthropic/claude-opus-5.5")

NETWORK_WAITS = (5, 15, 30)  # a dropped venue Wi-Fi / DNS blip should cost seconds, not the run


def is_network_error(e: BaseException) -> bool:
    text = f"{type(e).__name__}: {e}".lower()
    return any(k in text for k in ("connecterror", "connecttimeout", "nodename nor servname", "name or service not known",
                                   "temporary failure in name resolution", "network is unreachable",
                                   "connection reset", "remoteprotocolerror", "readtimeout", "429",
                                   "concurrent requests limit"))


async def with_retry(make_call, waits=NETWORK_WAITS):
    """Await make_call(); on a network error (or rate limit) wait and try again."""
    for i, wait in enumerate((*waits, None)):
        try:
            return await make_call()
        except Exception as e:
            if wait is None or not is_network_error(e):
                raise
            await asyncio.sleep(wait)


async def complete(
    prompt: str,
    *,
    system: str | None = None,
    model: str | None = None,
    temperature: float = 1.0,
    max_tokens: int = 16000,
    step: Step | None = None,
    label: str = "llm",
) -> str:
    model = model or DEFAULT_MODEL
    args: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        # Claude Opus 5.5 can't disable reasoning; it comes back in a separate field, not in `output`
        "reasoning": True,
    }
    if not model.startswith("anthropic/"):  # current Claude models reject sampling params
        args["temperature"] = temperature
    if system:
        args["system_prompt"] = system
    res = await with_retry(lambda: fal_client.subscribe_async(ROUTER, arguments=args, client_timeout=600))
    if res.get("error"):
        raise RuntimeError(f"LLM error ({model}): {res['error']}")
    out = res.get("output") or ""
    if step is not None:
        step.tool_call(
            f"{ROUTER}:{label}",
            {"model": model, "system_prompt": system, "prompt": prompt, "temperature": temperature},
            {"output": out, "usage": res.get("usage")},
        )
    return out


def extract_json(text: str) -> Any:
    """Pull the first JSON object/array out of a model response (tolerates ``` fences and prose)."""
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    candidate = fenced.group(1) if fenced else text
    pairs = sorted(
        (("[", "]"), ("{", "}")),
        key=lambda p: candidate.find(p[0]) if candidate.find(p[0]) != -1 else len(candidate),
    )
    for opener, closer in pairs:  # outermost structure first
        start = candidate.find(opener)
        end = candidate.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(candidate[start : end + 1])
            except json.JSONDecodeError:
                continue
    return json.loads(candidate)  # raises with a useful message


async def complete_json(prompt: str, *, retries: int = 2, **kw: Any) -> Any:
    last: Exception | None = None
    for attempt in range(retries + 1):
        text = await complete(prompt if attempt == 0 else prompt + "\n\nReturn ONLY valid JSON, no prose.", **kw)
        try:
            return extract_json(text)
        except (json.JSONDecodeError, ValueError) as e:
            last = e
    raise RuntimeError(f"model did not return valid JSON after {retries + 1} attempts: {last}")
