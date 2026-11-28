"""LLM providers for the judge: Gemini (Google AI Studio) and fal (any-llm)."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request


class ProviderError(RuntimeError):
    pass


def _post_json(url: str, body: dict, headers: dict, timeout: int, retries: int = 5) -> dict:
    data = json.dumps(body).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, method="POST",
                                     headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:2000]
            last_err = ProviderError(f"HTTP {e.code} from {url}: {detail}")
            if e.code not in (408, 429, 500, 502, 503, 504):
                raise last_err from None
        except (urllib.error.URLError, TimeoutError) as e:
            last_err = ProviderError(f"Network error calling {url}: {e}")
        if attempt < retries:  # 2, 4, 8, 16, 30 s: rides out concurrency limits and short network drops
            time.sleep(min(30, 2 ** attempt * 2))
    raise last_err  # type: ignore[misc]


class GeminiProvider:
    name = "gemini"

    def __init__(self) -> None:
        self.api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not self.api_key:
            raise ProviderError("GEMINI_API_KEY is not set (add it to .env)")
        self.model = os.environ.get("GEMINI_MODEL", "gemini-2.5-pro")
        self.timeout = int(os.environ.get("JUDGE_TIMEOUT", "300"))

    def complete(self, system: str, user: str, temperature: float) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": temperature, "responseMimeType": "application/json"},
        }
        resp = _post_json(url, body, {"x-goog-api-key": self.api_key}, self.timeout)
        try:
            parts = resp["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError):
            raise ProviderError(f"Unexpected Gemini response: {json.dumps(resp)[:2000]}") from None
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))


class FalProvider:
    """Calls fal's any-llm endpoint (https://fal.ai/models/fal-ai/any-llm)."""
    name = "fal"

    def __init__(self) -> None:
        self.api_key = os.environ.get("FAL_KEY")
        if not self.api_key:
            raise ProviderError("FAL_KEY is not set (add it to .env)")
        self.endpoint = os.environ.get("FAL_LLM_ENDPOINT", "fal-ai/any-llm").strip("/")
        self.model = os.environ.get("FAL_LLM_MODEL", "google/gemini-2.5-pro")
        self.timeout = int(os.environ.get("JUDGE_TIMEOUT", "300"))

    def complete(self, system: str, user: str, temperature: float) -> str:
        try:  # fal's queue waits for a free slot instead of failing with "concurrent requests limit"
            import fal_client  # noqa: PLC0415 - optional; falls back to plain HTTP below
        except ImportError:
            fal_client = None
        if fal_client is not None:
            body = {"model": self.model, "system_prompt": system, "prompt": user, "reasoning": True}
            try:
                resp = fal_client.subscribe(self.endpoint, arguments=body, client_timeout=self.timeout + 600)
            except Exception as e:
                raise ProviderError(f"fal queue error: {e}") from None
            if resp.get("error"):
                raise ProviderError(f"fal error: {resp['error']}")
            out = resp.get("output")
            if not isinstance(out, str):
                raise ProviderError(f"Unexpected fal response: {json.dumps(resp)[:2000]}")
            return out
        url = f"https://fal.run/{self.endpoint}"
        # fal now rejects reasoning=false for reasoning models such as google/gemini-2.5-pro (HTTP 422);
        # the reasoning comes back in a separate field, so `output` is still just the answer
        body = {"model": self.model, "system_prompt": system, "prompt": user, "reasoning": True}
        resp = _post_json(url, body, {"Authorization": f"Key {self.api_key}"}, self.timeout)
        if resp.get("error"):
            raise ProviderError(f"fal error: {resp['error']}")
        out = resp.get("output")
        if not isinstance(out, str):
            raise ProviderError(f"Unexpected fal response: {json.dumps(resp)[:2000]}")
        return out


def get_provider(name: str | None):
    name = (name or os.environ.get("JUDGE_PROVIDER") or "").lower().strip()
    if not name:
        # Auto-pick whichever key is present, Gemini first.
        if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
            name = "gemini"
        elif os.environ.get("FAL_KEY"):
            name = "fal"
        else:
            raise ProviderError("No API key found. Set GEMINI_API_KEY or FAL_KEY in .env")
    if name == "gemini":
        return GeminiProvider()
    if name == "fal":
        return FalProvider()
    raise ProviderError(f"Unknown provider '{name}' (use 'gemini' or 'fal')")
