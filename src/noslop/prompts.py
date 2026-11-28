"""Stage 1: generate N diverse text-to-video prompts for a brief.

Diversity comes from splitting N into batches and giving each batch a different
creative lens (sampled fresh every run), so batches can run in parallel without
converging on the same idea. Scraper insights, when present, are injected as
reference material.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
from pathlib import Path

from . import llm
from .trace import Tracer
from .types import Brief, PromptCandidate

LENSES = [
    "macro product cinematography: extreme close-ups, tactile materials, light raking across surfaces",
    "documentary vérité: handheld, natural light, a real person in a real moment",
    "surreal visual metaphor: the product's core benefit shown as an impossible physical event",
    "single unbroken tracking shot that reveals a story as the camera moves",
    "comedic micro-sketch with a twist ending in the final second",
    "ASMR / sensory: sound-led, slow, satisfying textures and foley",
    "first-person POV of the user in the middle of using it",
    "nature analogy: the product's behaviour mirrored by an animal, plant or weather",
    "retro-futurist: a nostalgic film stock or era colliding with the product",
    "kinetic abstract: bold colour fields, geometry and motion moving in rhythm to an implied beat",
    # ad formats (Luma ad-prompting guide)
    "cinematic product showcase: lighting, textures and materials doing the talking, slow push-in, commercial luxury feel",
    "UGC: smooth or selfie-style handheld phone feel, natural window light, a relatable person in a real lived-in space, authentic over polished",
    "problem -> solution: open on a small, specific everyday frustration; the product quietly resolves it",
    "unboxing / first touch: overhead, then eye level as the product emerges and is handled for the first time",
    "miniature world: tilt-shift or tabletop scale, toy-like and charming",
    "cinematic drama: a single high-stakes moment, golden hour, anamorphic feel",
    "time manipulation: slow motion, time-lapse or reversed time as the hook",
    "culture & place: rooted in a specific city, subculture or ritual",
    "before/after transformation within a single continuous shot",
    "dreamlike stop-motion or claymation aesthetic",
    "hyper-real CGI showcase: product floating, assembling, or exploding into parts",
    "intimate portrait: a face, a reaction, the emotion the product creates",
]

SYSTEM = """You are an award-winning creative director who writes prompts for frontier text-to-video models (Kling, Seedance, Veo, Wan, MiniMax).
You know what these models render well and what they botch. Treat each prompt as a structured creative brief, not a list of buzzwords.

Write every concept with the S.C.E.N.E. structure (each field is 1-2 plain sentences):
- Subject: exactly what is on screen. ONE clear subject, described physically and concretely from facts in the brief
  (materials, colour, shape, size). Never invent product features.
- Context: environment, lighting, time of day, colour palette.
- Event: ONE clear, simple physical action or interaction - the single thing that happens. Open on the problem, tension
  or context and let the product resolve it. The hook must land in the first 2 seconds and be VISUALLY SURPRISING:
  an unexpected image, scale, juxtaposition or reaction a viewer has not seen in an ad before - never a quiet,
  ordinary opener (a dripping tap, someone sitting at a desk, a product just resting). Simple to render, but striking.
- Nuance: camera + lens + mood. Use ONE simple camera move from: locked-off static, slow push-in, pull back, slow pan,
  dolly, tracking, crane, overhead, smooth handheld, selfie-style handheld. Add lens/depth of field and mood.
  Never complex moves (fast orbits, 360 spins, whip pans) - they cause morphing.
- Exclusions: what to leave out to avoid AI glitches, tailored to this shot (e.g. no distorted hands, no extra products,
  no fake logos, no distorted labels, no on-screen text, no background clutter, no morphing).
Plus:
- Audio: one line on sound (music feel, foley, ambience) - several models generate audio.
- Final frame: a strong, memorable end frame that leaves clean negative space (state where) so a title/CTA can be
  overlaid in editing later.

Hard rules:
- The product must DO ITS REAL JOB on screen: its actual function from the brief (e.g. recording a sound and playing it
  back, brewing, running, transcribing) causes the event. Never a magic remote that controls the world, never a prop.
- At most ONE moving subject (one person, one animal or one object). No crowds, flocks, swarms, dozens of objects,
  synchronised groups, or chains of actions - one cause, one effect.
- Never name or quote text printed on the product (key labels, logos, screen text); describe colours and shapes instead.
- One continuous 5-8 s shot. No cuts, no multi-scene montages.
- Never ask the model to render legible text, headlines, prices, UI, slogans or exact logos.
- No real celebrities or identifiable real people.
- Avoid generic ad clichés (people smiling at camera, stock "lifestyle" montage, "teleprompter" energy, forced product placement).
"""

BATCH_TEMPLATE = """# Brief
{brief}

{product_block}{insights_block}{history_block}# Your task
Write {n} distinct video concepts for this brief, all under this creative lens:
  LENS: {lens}
Wildcard constraint for this batch (interpret loosely): {wildcard}

Within the batch, vary subject, setting, camera move, pacing and emotional tone - no two should feel alike.
Keep the whole concept tight: about 60-130 words across all fields.

Return ONLY a JSON array of {n} objects with keys:
  "concept": one-line idea,
  "subject", "context", "event", "nuance", "exclusions", "audio", "final_frame": the S.C.E.N.E. fields (plain sentences),
  "duration_s": integer 5-8 (shorter is fine if the idea is tight),
  "aspect_ratio": "16:9" (YouTube/landscape) or "9:16" (Reels/TikTok) - pick what suits the concept,
  "rationale": one sentence on why a viewer would keep watching
"""

SCENE_FIELDS = ("subject", "context", "event", "nuance", "audio", "final_frame", "exclusions")


def assemble_prompt(scene: dict[str, str]) -> str:
    """Join S.C.E.N.E. fields in a fixed order so every model sees the same structure."""
    parts = [scene.get("subject", ""), scene.get("context", ""), scene.get("event", ""), scene.get("nuance", "")]
    if scene.get("audio"):
        parts.append(f"Audio: {scene['audio']}")
    if scene.get("final_frame"):
        parts.append(f"Final frame: {scene['final_frame']}")
    if scene.get("exclusions"):  # already phrased as "no X, no Y"
        ex = scene["exclusions"].strip()
        parts.append(ex[0].upper() + ex[1:])
    return " ".join(p.strip().rstrip(".") + "." for p in parts if p and p.strip())

WILDCARDS = [
    "no humans on screen",
    "the colour palette is limited to two colours plus black",
    "it must work with the sound off",
    "the camera never stops moving",
    "set entirely at night",
    "the product appears only in the last third",
    "it should feel like a memory",
    "one single object is the protagonist",
    "humour through understatement",
    "shot as if on 16mm film",
    "the first frame must be confusing, the last frame must explain it",
    "weather plays a role",
]


HISTORY_LIMIT = 40  # most recent concepts shown to the generator


def load_concept_history(brief_dir: Path) -> list[str]:
    f = brief_dir / "concept_history.jsonl"
    if not f.is_file():
        return []
    rows = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r["concept"] for r in rows][-HISTORY_LIMIT:]


def save_concept_history(brief_dir: Path, run_id: str, concepts: list[PromptCandidate]) -> None:
    """Record shortlisted concepts so future runs on this brief steer away from them."""
    brief_dir.mkdir(parents=True, exist_ok=True)
    with (brief_dir / "concept_history.jsonl").open("a", encoding="utf-8") as f:
        for c in concepts:
            f.write(json.dumps({"run_id": run_id, "id": c.id, "concept": c.concept}) + "\n")


def load_insights(brief: Brief, insights_dir: Path, extra: list[Path] | None = None) -> str:
    """Scraper output contract: markdown/text files in insights/.

    - insights/_global.md      -> applies to every brief
    - insights/<brief-slug>.md -> applies to one brief
    - any --insights paths passed on the CLI
    """
    paths = [insights_dir / "_global.md", insights_dir / f"{brief.slug}.md", *(extra or [])]
    chunks = [p.read_text(encoding="utf-8").strip() for p in paths if p.is_file()]
    return "\n\n".join(c for c in chunks if c)


async def generate_prompts(
    brief: Brief,
    tracer: Tracer,
    *,
    n: int = 50,
    batch_size: int | None = None,  # default: spread over up to 5 lenses (n=10 -> 5 batches of 2)
    insights: str = "",
    product_description: str = "",
    avoid_concepts: list[str] | None = None,
    rng: random.Random | None = None,
    model: str | None = None,
) -> list[PromptCandidate]:
    rng = rng or random.Random()
    product_block = (
        "# Product reference photo\n"
        "A real photo of the product is given to the video model as a reference, so its look is locked in. "
        f"In the photo: {product_description}\n"
        "Keep the Subject consistent with this description, but put it in any context and story you like - "
        "the photo is NOT the first frame.\n\n"
        if product_description
        else ""
    )
    history_block = (
        "# Already used in earlier runs - do NOT reuse these ideas, settings or central images, or close variants\n"
        + "\n".join(f"- {c}" for c in avoid_concepts)
        + "\n\n"
        if avoid_concepts
        else ""
    )
    batch_size = batch_size or max(1, math.ceil(n / 5))
    n_batches = math.ceil(n / batch_size)
    lenses = rng.sample(LENSES, k=min(n_batches, len(LENSES)))
    while len(lenses) < n_batches:
        lenses.append(rng.choice(LENSES))
    insights_block = (
        "# What makes great videos (research notes - use as inspiration, do not copy)\n" + insights + "\n\n"
        if insights
        else ""
    )

    async def one_batch(i: int) -> list[PromptCandidate]:
        size = min(batch_size, n - i * batch_size)
        lens, wildcard = lenses[i], rng.choice(WILDCARDS)
        user = BATCH_TEMPLATE.format(
            brief=brief.text, product_block=product_block, insights_block=insights_block,
            history_block=history_block, n=size, lens=lens, wildcard=wildcard,
        )
        with tracer.step(
            f"generate-prompts-batch-{i + 1}",
            model=model or llm.DEFAULT_MODEL,
            inputs={"lens": lens, "wildcard": wildcard, "n": size, "has_insights": bool(insights)},
            prompt=user,
        ) as st:
            raw = await llm.complete_json(user, system=SYSTEM, model=model, step=st, label="generate-prompts")
            if isinstance(raw, dict):  # tolerate {"prompts": [...]}
                raw = next((v for v in raw.values() if isinstance(v, list)), [])
            out: list[PromptCandidate] = []
            for item in raw[:size]:
                try:
                    scene = {k: str(item[k]).strip() for k in SCENE_FIELDS if item.get(k)}
                    if not {"subject", "event"} <= scene.keys():
                        continue
                    out.append(
                        PromptCandidate(
                            id="",  # assigned after gather
                            lens=lens,
                            concept=str(item.get("concept", "")),
                            prompt=assemble_prompt(scene),
                            scene=scene,
                            duration_s=max(5, min(8, int(item.get("duration_s", 6)))),
                            aspect_ratio=item.get("aspect_ratio") if item.get("aspect_ratio") in ("16:9", "9:16") else "16:9",
                            rationale=str(item.get("rationale", "")),
                        )
                    )
                except (KeyError, TypeError, ValueError):
                    continue
            st.output(count=len(out))
            return out

    results = await asyncio.gather(*(one_batch(i) for i in range(n_batches)), return_exceptions=True)
    candidates: list[PromptCandidate] = []
    for r in results:
        if isinstance(r, BaseException):
            print(f"  ! prompt batch failed: {r}")
            continue
        candidates.extend(r)
    for idx, c in enumerate(candidates, 1):
        c.id = f"p{idx:02d}"
    if not candidates:
        raise RuntimeError("no prompts generated - check FAL_KEY and the LLM model id")
    return candidates
