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
    brief_type: str = ""  # "product" (one thing that does a job) | "brand" (a company/range) | "service" (app/platform)
    brand_promise: str = ""  # what the brand stands for, from the brief - brand ads must express THIS
    brand_codes: list[str] = []  # renderable signals that make it unmistakably this brand (no text/wordmarks)
    recognition_test: str = ""  # how a viewer knows whose ad it is before the end card
    product_function: str  # what it physically does, as something a camera can see or hear
    audience: str = ""
    key_facts: list[str] = []  # concrete facts from the brief only
    see_and_say: str = ""  # a natural way the brand can be both seen and heard
    obvious_ideas: list[str] = []  # the median AI ad's concepts -> banned


PROMPT = """# Brief
{brief}

{product}You are preparing a creative team to make a short video ad for this brief. Return ONLY JSON with keys:
  "brief_type": "product" if it promotes one specific product that does a job, "brand" if it promotes a company or a
                whole range (e.g. a sportswear brand), "service" if it is an app, platform or service,
  "brand_promise": one sentence - what this brand stands for and wants viewers to feel, taken from the brief
                   (e.g. for a sportswear brand: athletes and personal ambition), not a product feature,
  "brand_codes": 3-5 things a video model can render that make the ad unmistakably THIS brand without any text -
                 a signature product, a logo SHAPE on the product, colours, settings, the kind of people
                 (e.g. "the swoosh shape clearly on the side of the shoe"); never wordmarks or slogans,
  "recognition_test": one sentence - what a viewer must see in the first seconds to know whose ad this is,
  "product_function": one sentence - what the product physically DOES, phrased as something a camera can see or hear
                      (for brand briefs: what the signature product does for the people who use it),
  "audience": one phrase,
  "key_facts": up to 6 concrete facts taken ONLY from the brief (features, materials, use) - never invent,
  "see_and_say": one sentence - a natural moment where the brand/product is both visible and heard,
  "obvious_ideas": 10 concepts that a typical AI-generated ad for this would use - the clichés and first ideas
                   every team will have (be specific: "a producer nodding along in a dim home studio", not "music")."""


def as_block(br: BriefRead) -> str:
    facts = "\n".join(f"- {f}" for f in br.key_facts)
    banned = "\n".join(f"- {o}" for o in br.obvious_ideas)
    codes = "\n".join(f"- {c}" for c in br.brand_codes)
    if br.brief_type in ("brand", "service"):
        core = (f"Brief type: {br.brief_type.upper()} - the ad must express the brand promise, not demo a feature.\n"
                f"Brand promise (the story must express this): {br.brand_promise}\n"
                f"Signature product / what it does for people: {br.product_function}\n")
    else:
        core = f"Brief type: PRODUCT\nWhat it does (show this): {br.product_function}\n"
    return (
        "# Brief read\n"
        + core
        + (f"Brand codes (use them early and clearly):\n{codes}\n" if codes else "")
        + (f"RECOGNITION TEST (mandatory): {br.recognition_test} A viewer must know whose ad this is BEFORE the end "
           f"card. A concept that only reveals the brand at the end, or whose product could be anyone's, fails the "
           f"brief: judges should cap brief fit at 2 for it.\n" if br.recognition_test else "")
        + (f"Audience: {br.audience}\n" if br.audience else "")
        + (f"Facts you may use:\n{facts}\n" if facts else "")
        + (f"See-and-say moment idea: {br.see_and_say}\n" if br.see_and_say else "")
        + "\n"
        + (f"# Banned obvious ideas (the median AI ad - do NOT use these or close variants)\n{banned}\n\n" if banned else "")
    )


async def read_brief(brief: Brief, cache: Path, tracer: Tracer, *, product_description: str = "",
                     refresh: bool = False, model: str | None = None) -> BriefRead | None:
    cached = BriefRead.model_validate_json(cache.read_text(encoding="utf-8")) if cache.is_file() else None
    if cached is not None and cached.brief_type and not refresh:  # reads from before brief_type existed: redo
        br = cached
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


def judge_guidance(br: BriefRead | None, research_checks: str = "", mode_guidance: str = "") -> str:
    """Per-run guidance for the team judge (judge/ --guidance): turns the brief read into hard rules."""
    parts = ["# Per-run judging guidance (generated by the harness from the brief read and team research)", ""]
    if br:
        parts.append("## Recognition (hard fail)")
        if br.recognition_test:
            parts.append(f"- Recognition test for this brief: {br.recognition_test}")
        parts.append("- If a viewer could NOT tell whose ad this is before the final end card (the brand only appears "
                     "in the voice-over or end card, or the product could be anyone's), add hard fail HFG with "
                     "reason 'recognition'.")
        if br.brand_codes:
            parts.append("- Brand codes that should be on screen early: " + "; ".join(br.brand_codes))
        if br.brief_type in ("brand", "service"):
            parts.append(f"- This is a {br.brief_type.upper()} brief. The ad must express the brand promise: "
                         f"{br.brand_promise} A mechanical feature demo, or a gag where the product is incidental "
                         f"(e.g. an animal or object as the hero of a brand about people), gets brief_fit at most 2.")
        else:
            parts.append(f"- This is a PRODUCT brief. The product must visibly do its real job: {br.product_function} "
                         f"If it is only a prop, or a magic remote controlling the world, brief_fit is at most 2.")
        if br.obvious_ideas:
            parts += ["", "## Brief-specific slop markers (add to the slop baseline)",
                      "- A concept that is one of these, or a close variant, scores originality 1-2:"]
            parts += [f"  - {o}" for o in br.obvious_ideas]
    parts += ["", "## Lessons from reviewing our own rendered ads (apply to every candidate)",
              "- Twist on screen: the 'Twist' line is a claim, not proof. Look for the shot that SHOWS it ('on screen: "
              "shot N'). If the twist is a motive, intention or backstory no shot shows (e.g. 'he does it on purpose' "
              "with no visible choice), score surprise at most 2 and say so.",
              "- Hook: if shot 1 has no clear motion in its first second, or its action is defined by something NOT "
              "happening ('barely moves', 'stays in place'), score ad_strength at most 3 - it renders as a static shot.",
              "- Hard physics: if the idea depends on cloth billowing, faces deforming, objects defying wind or gravity, "
              "or anything moving 'almost but not quite', score feasibility at most 2. These are what video models get "
              "wrong, and a feasibility problem in the hook or the twist sinks the whole ad.",
              "- Screen text: video models render readable text on screens and documents as gibberish. If the idea "
              "depends on the viewer READING a screen, notes or a document, score feasibility at most 2; a screen kept "
              "out of focus, angled away or shown as abstract UI shapes is fine.",
              "- Continuity: storyboards whose shots change setting materials (tiles to boards, pier to beach) or "
              "introduce new elements late invite visible glitches; prefer one consistent location."]
    if research_checks:
        parts += ["", "## Team research: what separates over-performing promo videos",
                  "Use these when scoring originality, surprise and ad_strength (they don't change the weights):",
                  research_checks.split("\n", 1)[1] if research_checks.startswith("#") else research_checks]
    if mode_guidance:
        parts += ["", mode_guidance]
    parts += ["", "Keep the default weights."]
    return "\n".join(parts).strip() + "\n"
