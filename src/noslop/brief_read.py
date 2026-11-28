"""Stage 0b: read the brief once - what the product physically does, and the obvious ideas to ban.

"Sameness is the ad-specific slop": the competitor to beat is the median AI ad, so we ask
the LLM to name the concepts that median ad would use and ban them in generation.
Cached per brief in outputs/<slug>/brief_read.json.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from pydantic import BaseModel

from . import llm
from .trace import Tracer
from .types import Brief


TIMEOUT_S = 120  # optional step: skip it rather than stall the run


class BriefRead(BaseModel):
    product_function: str  # what it physically does, as something a camera can see or hear
    audience: str = ""
    key_facts: list[str] = []  # concrete facts from the brief only
    see_and_say: str = ""  # a natural way the brand can be both seen and heard
    obvious_ideas: list[str] = []  # the median AI ad's concepts -> banned


PROMPT = """# Brief
{brief}

{product}You are preparing a creative team to make a short video ad for this brief. Return ONLY JSON with keys:
  "product_function": one sentence - what the product physically DOES, phrased as something a camera can see or hear,
  "audience": one phrase,
  "key_facts": up to 6 concrete facts taken ONLY from the brief (features, materials, use) - never invent,
  "see_and_say": one sentence - a natural moment where the brand/product is both visible and heard,
  "obvious_ideas": 10 concepts that a typical AI-generated ad for this would use - the clichés and first ideas
                   every team will have (be specific: "a producer nodding along in a dim home studio", not "music")."""


def as_block(br: BriefRead) -> str:
    facts = "\n".join(f"- {f}" for f in br.key_facts)
    banned = "\n".join(f"- {o}" for o in br.obvious_ideas)
    return (
        "# Brief read\n"
        f"What it does (show this): {br.product_function}\n"
        + (f"Audience: {br.audience}\n" if br.audience else "")
        + (f"Facts you may use:\n{facts}\n" if facts else "")
        + (f"See-and-say moment idea: {br.see_and_say}\n" if br.see_and_say else "")
        + "\n"
        + (f"# Banned obvious ideas (the median AI ad - do NOT use these or close variants)\n{banned}\n\n" if banned else "")
    )


async def read_brief(brief: Brief, cache: Path, tracer: Tracer, *, product_description: str = "",
                     refresh: bool = False, model: str | None = None) -> BriefRead | None:
    if cache.is_file() and not refresh:
        br = BriefRead.model_validate_json(cache.read_text(encoding="utf-8"))
        with tracer.step("brief-read", inputs={"cached": True}) as st:
            st.output(**br.model_dump())
        return br
    product = f"# Product photo description\n{product_description}\n\n" if product_description else ""
    user = PROMPT.format(brief=brief.text, product=product)
    with tracer.step("brief-read", model=model or llm.DEFAULT_MODEL, prompt=user) as st:
        try:
            raw = await asyncio.wait_for(
                llm.complete_json(user, model=model, step=st, label="brief-read", max_tokens=6000), timeout=TIMEOUT_S)
            br = BriefRead.model_validate(raw)
        except Exception as e:  # never block the run on this
            st.output(skipped=f"{type(e).__name__}: {e}")
            return None
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(br.model_dump_json(indent=2), encoding="utf-8")
        st.output(**br.model_dump())
        return br
