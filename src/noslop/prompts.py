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

SYSTEM = """You are an award-winning creative director planning single-shot video ads for frontier text-to-video models
(Kling, Seedance, Veo, Wan, MiniMax). You plan each shot as a structured spec, like a shot brief for a cinematographer;
code turns your spec into the final prose prompt.

What the research on these models says (follow it):
- One camera move, one subject action, one lighting recipe per shot. Stacked moves or actions merge or get ignored.
- Concrete, photographable nouns beat hype adjectives. NEVER use: stunning, beautiful, cinematic, epic, masterpiece,
  breathtaking, gorgeous, amazing, 8k, 4k, hyper-realistic, award-winning. Describe technique instead of naming directors.
- Say what you want, not what you don't. Use a negative only for one specific risk.
- Physical action needs a VISIBLE CONSEQUENCE (dust lifts, liquid ripples, the speaker grille buzzes) or it won't render.
- Shorter prompts are followed more reliably. A simple shot needs ~40-70 words in total; never pad.
- Shorter clips follow instructions better: default 5 s. Use 6-8 s only for a shot with 2-3 timed beats.
- Multi-step action written as prose collapses into one mushy motion. If a shot truly needs 2-3 beats, give them as
  timecoded beats; otherwise give one action.
- State the sound explicitly with labels - "SFX: ...", "Ambient: ...", dialogue in quotes - and write "No music." when you
  mean it; silence on sound gets you random music.

What advertising adds (Google ABCD):
- ATTRACT: the first 2 seconds decide everything - a surprising image, tight framing and a sound cue from frame one.
  No slow establishing shot, no quiet ordinary opener.
- BRAND: the product is clearly visible within the first 2 seconds and doing its real job, not just on the end card.
- CONNECT: humour or genuine feeling; polish won't rescue a flat idea.
- DIRECT: titles and the call to action are added later in code - leave clean negative space in the final frame.
- Sameness is the slop: your competitor is the median AI ad. Never use the banned obvious ideas.

Hard rules:
- The product must DO ITS REAL JOB on screen: its actual function from the brief causes the event. Never a magic remote
  that controls the world, never a prop.
- At most ONE moving subject (one person, one animal or one object). No crowds, flocks, swarms, dozens of objects or
  synchronised groups.
- Never ask the model to render text: no signage, labels, slogans or logos, and never name or quote text printed on the
  product - describe colours and shapes instead. Dialogue in the audio line is fine (short).
- One continuous shot, no cuts. No real celebrities or identifiable real people.
"""

BATCH_TEMPLATE = """# Brief
{brief}

{brief_read_block}{product_block}{insights_block}{history_block}# Your task
Write {n} distinct single-shot video ads for this brief, all under this creative lens:
  LENS: {lens}
Wildcard constraint for this batch (interpret loosely): {wildcard}

Within the batch, vary subject, setting, camera move, pacing and emotional tone - no two should feel alike.

Return ONLY a JSON array of {n} objects. Every text field is plain English, one short sentence or phrase:
  "concept": one-line idea,
  "framing": framing + angle + lens + depth of field (e.g. "Tight close-up, low angle, 85mm, shallow depth of field"),
  "camera_move": exactly ONE of: locked-off static, slow push-in, slow pull back, slow pan, dolly, tracking, crane,
                 overhead, smooth handheld, selfie-style handheld,
  "subject": the subject with only the details that must stay stable{subject_hint},
  "action": the ONE action (omit or leave "" when you use beats),
  "beats": [] or 2-3 objects {{"t": "00:00-00:02", "beat": "..."}} covering the whole clip - only if the shot truly needs them,
  "consequence": what visibly changes because of the action,
  "context": 3-5 visible elements of the setting, comma-separated,
  "light": light source and quality (e.g. "hard sodium streetlight from the left"),
  "palette": 3-5 named colours,
  "audio": labelled sound brief, e.g. "SFX: ... Ambient: ... No music.",
  "final_frame": the last image, with clean negative space for a title (say where),
  "guard": "" or ONE specific risk phrased positively (e.g. "hands stay out of frame"),
  "product_visible_s": seconds until the product is first clearly visible (aim for 0-2),
  "duration_s": integer 4-8 (5 unless beats need more),
  "aspect_ratio": "16:9" (YouTube/landscape) or "9:16" (Reels/TikTok) - pick what suits the concept,
  "rationale": one sentence on why a viewer would keep watching
"""

SCENE_FIELDS = ("framing", "camera_move", "subject", "action", "consequence", "context", "light", "palette",
                "audio", "final_frame", "guard", "product_visible_s")


def _sentence(text: str) -> str:
    t = text.strip().rstrip(".")
    return (t[0].upper() + t[1:] + ".") if t else ""


def assemble_prompt(scene: dict[str, str], beats: list[dict] | None = None) -> str:
    """Render a shot spec as plain prose in the research's order: cinematography, subject, action (or timecoded
    beats), consequence, context, light + palette, audio, final frame, guard - then repeat the camera cue last,
    because some models weight the end of the prompt."""
    move = scene.get("camera_move", "").strip()
    parts = [_sentence(", ".join(x for x in (scene.get("framing", "").strip().rstrip("."), move) if x)),
             _sentence(scene.get("subject", ""))]
    if beats:
        parts.append(" ".join(f"[{b['t']}] {_sentence(b['beat'])}" for b in beats))
    else:
        parts.append(_sentence(scene.get("action", "")))
    parts += [_sentence(scene.get("consequence", "")), _sentence(scene.get("context", ""))]
    light, palette = scene.get("light", "").strip().rstrip("."), scene.get("palette", "").strip().rstrip(".")
    if light or palette:
        parts.append(_sentence("; ".join(x for x in (light, f"palette: {palette}" if palette else "") if x)))
    if scene.get("audio"):
        parts.append(_sentence(scene["audio"]))
    if scene.get("final_frame"):
        parts.append(f"Final frame: {_sentence(scene['final_frame'])}")
    parts.append(_sentence(scene.get("guard", "")))
    if move:
        parts.append(f"Camera: {move.rstrip('.')}.")
    return " ".join(p for p in parts if p)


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
    brief_read_block: str = "",
    rng: random.Random | None = None,
    model: str | None = None,
) -> list[PromptCandidate]:
    rng = rng or random.Random()
    product_block = (
        "# Product reference photo\n"
        "A real photo of the product is given to the video model as a reference, so its look is locked in. "
        f"In the photo: {product_description}\n"
        "Because the photo carries the product's identity, keep the subject field SHORT (identity is locked) and spend "
        "words on action and motion. Put it in any context and story you like - the photo is NOT the first frame.\n\n"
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
            brief=brief.text, brief_read_block=brief_read_block, product_block=product_block,
            insights_block=insights_block, history_block=history_block, n=size, lens=lens, wildcard=wildcard,
            subject_hint=" (keep it to ~10 words: a reference photo locks the product's look)" if product_description else "",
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
                    scene = {k: str(item[k]).strip() for k in SCENE_FIELDS if item.get(k) not in (None, "")}
                    beats = [b for b in (item.get("beats") or []) if isinstance(b, dict) and b.get("beat")][:3]
                    for b in beats:
                        b["t"] = str(b.get("t") or "").strip() or "00:00-00:02"
                    if beats:
                        scene["beats"] = json.dumps(beats)
                    if "subject" not in scene or not (scene.get("action") or beats):
                        continue
                    out.append(
                        PromptCandidate(
                            id="",  # assigned after gather
                            lens=lens,
                            concept=str(item.get("concept", "")),
                            prompt=assemble_prompt(scene, beats),
                            scene=scene,
                            duration_s=max(4, min(8, int(item.get("duration_s", 5)))),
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
