"""Stage 1: generate N diverse text-to-video prompts for a brief.

Diversity comes from splitting N into batches and giving each batch a different
creative lens (sampled fresh every run), so batches can run in parallel without
converging on the same idea. Scraper insights, when present, are injected as
reference material.
"""

from __future__ import annotations

import asyncio
import json
import os
import math
import random
from pathlib import Path

from .log import say
from . import knowledge, llm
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
- Shorter prompts are followed more reliably. WORD BUDGET: each field at most ~10 words (context: a list of 3-5
  nouns; audio: one label line); a whole shot ~50-80 words, ~100 with beats. Cut adjectives before nouns. Never pad.
- Shorter clips follow instructions better: each shot is ~5 s (4-6 s; up to 8 s only for a shot with timed beats).
- Multi-step action written as prose collapses into one mushy motion. If a shot truly needs 2-3 beats, give them as
  timecoded beats; otherwise give one action.
- State the sound explicitly with labels - "SFX: ...", "Ambient: ...", dialogue in quotes - and write "No music." when you
  mean it; silence on sound gets you random music.

What advertising adds (Google ABCD):
- ATTRACT: the first 2 seconds decide everything - a surprising image, tight framing and a sound cue from frame one.
  No slow establishing shot, no quiet ordinary opener.
- BRAND: the product is clearly visible within the first 2 seconds, carrying its brand codes, not just on the end card.
- CONNECT: humour or genuine feeling; polish won't rescue a flat idea.
- DIRECT: titles and the call to action are added later in code - leave clean negative space in the final frame.
- Sameness is the slop: your competitor is the median AI ad. Never use the banned obvious ideas.

Storyboards (when asked for several shots):
- Each shot is rendered separately and the shots are stitched, so EVERY shot must stand on its own as a full spec:
  restate the subject's stable details in each shot. One action per shot.
- Give each shot a purpose: hook (shot 1, always), proof (the product doing its job), brand, payoff (last shot).
- transition for shots 2+: "continue" = this shot starts exactly where the previous one ended (same framing, the
  action carries on) or "cut" = a new angle or framing of the same world (same character, setting, light and palette).
- One light recipe and one palette shared by every shot, so the cut-together ad looks like one film.
- NO MUSIC in any shot: each shot's sound is generated separately, so music would jump at every cut. Use SFX and
  ambience only, and end every audio line with "No music." Voice-over is added after editing.
- Only the LAST shot has a final_frame (with clean negative space for the end card).

Hard rules:
- HOOK (shot 1): something clearly MOVES in the first second, and the first frame is already a surprise. Never a static
  product, a slow establishing shot, or an action defined by what does NOT happen ("barely moves", "stays in place").
  Use motion these models render reliably (running, jumping, splashing, falling, spinning, a fast camera move), not
  subtle or counter-intuitive physics (cloth ballooning, faces rippling, things moving against the wind).
- THE TWIST MUST BE ON SCREEN: with the sound off, a viewer must SEE it happen in a shot - a visible choice, reveal or
  reversal. A motive, backstory or intention that no shot shows is not a twist (e.g. "he runs into the storm on
  purpose" only works if a shot shows him choosing the storm over shelter). Say which shot in twist_on_screen.
- RECOGNITION: a viewer must know whose ad this is BEFORE the end card. Apply the brief read's recognition test and
  put its brand codes on screen in the first 2 seconds. If the product could be anyone's, the concept fails.
- PRODUCT briefs: the product must DO ITS REAL JOB on screen - its actual function causes the event. Never a magic
  remote that controls the world, never a prop.
- BRAND briefs: the story must express the BRAND PROMISE (e.g. athletes and personal ambition), told through people
  using the signature product - not a mechanical feature demo (a squeak, a grip test) and not a gag where the product
  is incidental. Animals or objects can't be the hero of a brand ad about people.
- At most ONE moving subject (one person, one animal or one object). No crowds, flocks, swarms, dozens of objects or
  synchronised groups.
- Never ask the model to render text: no signage, labels, slogans or wordmarks, and never name or quote text printed on
  the product - describe colours and shapes instead. A simple brand mark SHAPE on the product (e.g. "a white swoosh
  on the side of the shoe") is allowed and, for brand briefs, expected. Dialogue in the audio line is fine (short).
- SCREENS: video models turn any readable text on a laptop, phone or document into gibberish. If a screen, app,
  notes or a document is on camera, never make the viewer read it: angle it away, keep it out of focus, or show the
  UI as abstract shapes (grey text blocks, coloured cards, a waveform). Write that into the shot (e.g. "laptop screen
  soft and out of focus"). The product's own wordmark only appears if the reference image carries it.
- One continuous shot, no cuts. No real celebrities or identifiable real people.
"""

BATCH_TEMPLATE = """# Brief
{brief}

{brief_read_block}{product_block}{insights_block}{history_block}# Your task
Write {n} distinct video ads for this brief, each a storyboard of {shots_spec}, all built on this {lens_kind}:
  {lens}
Wildcard constraint for this batch (interpret loosely): {wildcard}
{mode_block}
Within the batch, vary subject, setting, camera language, pacing and emotional tone - no two should feel alike.

Return ONLY a JSON array of {n} objects. Every text field is plain English, one short sentence or phrase:
  "concept": one-line idea,
  "aspect_ratio": "16:9" (YouTube/landscape) or "9:16" (Reels/TikTok) - pick what suits the concept,
  "light": the ONE light recipe for every shot: source and quality (e.g. "hard sodium streetlight from the left"),
  "palette": the ONE palette for every shot: 3-5 named colours,
  "rationale": one sentence on why a viewer would keep watching,
  "twist": the one retellable twist or mechanic, as a viewer would tell a friend in one sentence,
  "twist_on_screen": "shot N: what the camera shows that makes the twist visible" (an action, never a motive),
{mode_fields}  "music_brief": "" or the score you'd want under the whole ad (feel, tempo, instruments) - added later, never in shots,
  "shots": [ one object per shot, in order, with:
    "purpose": "hook" | "proof" | "brand" | "payoff",
    "transition": "first" for shot 1, then "continue" or "cut",
    "duration_s": integer 4-6 (5 unless the shot has beats; up to 8 with beats),
    "framing": framing + angle + lens + depth of field,
    "camera_move": exactly ONE of: locked-off static, slow push-in, slow pull back, slow pan, dolly, tracking, crane,
                   overhead, smooth handheld, selfie-style handheld,
    "subject": the subject with only the details that must stay stable{subject_hint},
    "action": the ONE action (omit or "" when you use beats),
    "beats": [] or 2-3 objects {{"t": "00:00-00:02", "beat": "..."}} (times relative to this shot),
    "consequence": what visibly changes because of the action,
    "context": 3-5 visible elements of the setting, comma-separated,
    "audio": labelled sound for this shot, e.g. "SFX: ... Ambient: ... No music.",
    "guard": "" or ONE specific risk phrased positively,
    "product_visible_s": (shot 1 only) seconds until the product is first clearly visible (aim for 0-2),
    "final_frame": (last shot only) the last image, with clean negative space for a title (say where)
  ]
"""

BATCH_TIMEOUT_S = float(os.environ.get("NOSLOP_BATCH_TIMEOUT", "180"))  # --batch-timeout

SCENE_FIELDS = ("framing", "camera_move", "subject", "action", "consequence", "context", "light", "palette",
                "audio", "final_frame", "guard", "product_visible_s")
PURPOSES = ("hook", "proof", "brand", "payoff")


def mode_line(mode: str, plan: dict) -> str:
    """One line for the judge: the mode and its key template fields."""
    if not mode:
        return ""
    keys = knowledge.MODE_KEY_FIELDS.get(mode, ())
    bits = [f"{k.replace('_', ' ')}: {plan[k]}" for k in keys if str(plan.get(k) or "").strip()]
    return f"Mode: {mode}" + (" - " + "; ".join(bits) if bits else "")


def storyboard_text(concept: str, shots: list[dict], twist: str = "", mode: str = "", mode_plan: dict | None = None) -> str:
    """The whole ad as a timed shot list - what the prompt judge reads."""
    ml = mode_line(mode, mode_plan or {})
    lines = ([f"Concept: {concept}"] if concept else []) + ([f"Twist: {twist}"] if twist else []) + ([ml] if ml else [])
    for sh in shots:
        tag = "" if sh["transition"] == "first" else f" · {sh['transition']}"
        lines.append(f"[Shot {sh['n']} · {sh['t0']}-{sh['t1']}s · {sh['purpose']}{tag}] {sh['prompt']}")
    return "\n".join(lines)


def parse_storyboard(item: dict, n_shots: int) -> tuple[list[dict], int] | None:
    """JSON storyboard -> shot dicts with rendered prompts. None if unusable."""
    raw_shots = [x for x in (item.get("shots") or []) if isinstance(x, dict)]
    lo, hi = (1, 1) if n_shots == 1 else (max(2, n_shots - 1), n_shots + 1)
    if not lo <= len(raw_shots) <= hi:
        return None
    shots, t = [], 0
    for k, sh in enumerate(raw_shots):
        merged = {**{f: item.get(f) for f in ("light", "palette")}, **sh}
        scene = {f: str(merged[f]).strip() for f in SCENE_FIELDS if merged.get(f) not in (None, "")}
        if k != len(raw_shots) - 1:
            scene.pop("final_frame", None)
        if k != 0:
            scene.pop("product_visible_s", None)
        beats = [b for b in (sh.get("beats") or []) if isinstance(b, dict) and b.get("beat")][:3]
        for b in beats:
            b["t"] = str(b.get("t") or "").strip() or "00:00-00:02"
        if beats:
            scene["beats"] = json.dumps(beats)
        if "subject" not in scene or not (scene.get("action") or beats):
            return None
        dur = max(4, min(8, int(sh.get("duration_s") or 5)))
        trans = "first" if k == 0 else (sh.get("transition") if sh.get("transition") in ("cut", "continue") else "cut")
        purpose = sh.get("purpose") if sh.get("purpose") in PURPOSES else ("hook" if k == 0 else "proof")
        shots.append({"n": k + 1, "purpose": purpose, "transition": trans, "duration_s": dur, "t0": t, "t1": t + dur,
                      "scene": scene, "prompt": assemble_prompt(scene, beats)})
        t += dur
    return shots, t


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


def compact_prompt(scene: dict[str, str], beats: list[dict] | None, limit: int, prefix: str = "",
                   first: bool = True) -> str:
    """assemble_prompt squeezed under `limit` characters (Kling multi-shot: 512 per shot). Drops the least
    important parts first: the repeated camera cue and guard, the shared look on later shots (the model keeps it
    within one generation), final frame, context, then trims the audio line; truncates only as a last resort."""
    sc = dict(scene)

    def render() -> str:
        text = assemble_prompt(sc, beats)
        return (prefix + " " + text).strip() if prefix else text

    steps = [("guard",), ("camera_repeat",)]
    if not first:
        steps += [("palette",), ("light",)]
    steps += [("final_frame",), ("context",), ("palette",), ("audio_short",), ("light",), ("consequence",)]
    text = render()
    for (step,) in steps:
        if len(text) <= limit:
            return text
        if step == "camera_repeat":
            mv = sc.get("camera_move", "")
            text = text[: -len(f" Camera: {mv.rstrip('.')}.")] if mv and text.endswith(f"Camera: {mv.rstrip('.')}.") else text
            if len(text) <= limit:
                return text
            continue
        if step == "audio_short" and sc.get("audio"):
            sc["audio"] = sc["audio"].split(".")[0]
        else:
            sc.pop(step, None)
        text = render()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    return cut[: max(cut.rfind(". ") + 1, cut.rfind(" "))].rstrip()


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


def writer_system() -> str:
    """The prompt writer's system prompt: research rules + the team's craft guide."""
    guide = knowledge.craft_guide()
    return SYSTEM + (
        "\n\n# Craft guide from our research on over-performing promo videos (moves to choose from, not a checklist)\n"
        + guide + "\n\n# What our pipeline can and can't do\n" + knowledge.PIPELINE_LIMITS if guide else "")


def candidate_from_item(item: dict, shots: int, lens: str, mode_key: str = "") -> PromptCandidate | None:
    """One storyboard JSON object (as the writer returns it) -> PromptCandidate (id unset). None if unusable."""
    parsed = parse_storyboard(item, shots)
    if parsed is None:
        return None
    sb, total = parsed
    concept = str(item.get("concept", ""))
    twist = str(item.get("twist", "")).strip()
    tos = str(item.get("twist_on_screen", "")).strip()
    if tos:
        twist = f"{twist} | on screen: {tos}"
    plan = item.get("mode_plan") if isinstance(item.get("mode_plan"), dict) else {}
    plan = {str(k): "; ".join(map(str, v)) if isinstance(v, list) else str(v)
            for k, v in plan.items() if v not in (None, "", [])}
    return PromptCandidate(
        id="",
        lens=lens,
        concept=concept,
        prompt=storyboard_text(concept, sb, twist, mode_key, plan) if len(sb) > 1 else sb[0]["prompt"],
        scene=sb[0]["scene"],
        shots=sb,
        twist=twist,
        mode=mode_key,
        mode_plan=plan,
        music_brief=str(item.get("music_brief", "")),
        duration_s=total,
        aspect_ratio=item.get("aspect_ratio") if item.get("aspect_ratio") in ("16:9", "9:16") else "16:9",
        rationale=str(item.get("rationale", "")),
    )


def item_from_candidate(c: PromptCandidate) -> dict:
    """The inverse of candidate_from_item: the storyboard as the writer's JSON, for revision."""
    twist, _, tos = c.twist.partition(" | on screen: ")
    shots = []
    for sh in c.shots:
        sc = dict(sh["scene"])
        sc.pop("light", None), sc.pop("palette", None)
        beats = json.loads(sc.pop("beats")) if sc.get("beats") else []
        shots.append({"purpose": sh["purpose"], "transition": sh["transition"], "duration_s": sh["duration_s"],
                      **sc, "beats": beats})
    first = c.shots[0]["scene"] if c.shots else c.scene
    return {"concept": c.concept, "aspect_ratio": c.aspect_ratio, "light": first.get("light", ""),
            "palette": first.get("palette", ""), "rationale": c.rationale, "twist": twist, "twist_on_screen": tos,
            **({"mode": c.mode, "mode_plan": c.mode_plan} if c.mode else {}),
            "music_brief": c.music_brief, "shots": shots}


async def generate_prompts(
    brief: Brief,
    tracer: Tracer,
    *,
    n: int = 50,
    batch_size: int | None = None,  # default 2 storyboards per batch (n=20 -> 10 parallel batches)
    insights: str = "",
    product_description: str = "",
    avoid_concepts: list[str] | None = None,
    brief_read_block: str = "",
    shots: int = 3,  # shots per storyboard (1 = single-shot ads)
    rng: random.Random | None = None,
    model: str | None = None,
    batch_timeout_s: float = BATCH_TIMEOUT_S,
    min_batches: int | None = None,  # default: half the batches (at least 3)
    no_humans_object: bool = False,  # object-only batches allow NO people at all (for --human-mix)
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
    # fal runs only a few requests at once per account (ours: 2) and every call has a fixed start-up cost, so a few
    # bigger batches beat many small ones: one batch per ad mode (comedy / hero / object) by default
    batch_size = batch_size or max(1, math.ceil(n / int(os.environ.get("NOSLOP_WRITER_BATCHES", "3"))))
    n_batches = math.ceil(n / batch_size)
    # creative direction per batch: the team's researched formats (taste_miner) if present, else our own lenses
    formats = knowledge.load_formats()
    pool, lens_kind = ([knowledge.format_lens(f) for f in formats], "researched ad format") if formats \
        else (LENSES, "creative lens")
    # ad modes (taste_miner/out/ad_mode.md): rotate comedy / hero / object across batches, so every run explores all
    # three; each batch's format is drawn from the mode's suggested formats when one is still unused
    modes = knowledge.load_modes()
    batch_modes: list[dict | None] = [None] * n_batches
    if modes:
        start = rng.randrange(len(modes))
        batch_modes = [modes[(start + i) % len(modes)] for i in range(n_batches)]
    if formats:
        lenses, used = [], set()
        for m in batch_modes:
            hinted = [f for f in formats if m and any(f["name"].lower().startswith(h.lower()) for h in m["formats"])]
            options = ([f for f in hinted if f["name"] not in used] or [f for f in formats if f["name"] not in used]
                       or formats)
            f = rng.choice(options)
            used.add(f["name"])
            lenses.append(knowledge.format_lens(f))
    else:
        lenses = rng.sample(pool, k=min(n_batches, len(pool)))
        while len(lenses) < n_batches:
            lenses.append(rng.choice(pool))
    guide = knowledge.craft_guide()
    system = writer_system()
    insights_block = (
        "# What makes great videos (research notes - use as inspiration, do not copy)\n" + insights + "\n\n"
        if insights
        else ""
    )

    async def one_batch(i: int) -> list[PromptCandidate]:
        size = min(batch_size, n - i * batch_size)
        lens, wildcard = lenses[i], rng.choice(WILDCARDS)
        mode = batch_modes[i]
        mode_block = (
            f"Ad mode for this batch: {mode['title'].upper()} (from our research - every ad in this batch uses this "
            f"mode; fill its template before writing shots, an empty or vague field means the idea isn't ready):\n"
            f"{mode['text']}\n{knowledge.MODE_PIPELINE_NOTES}\n" if mode else "")
        # comedy batches also get a few brand-safe meme formats (taste_miner/meme_miner.py), if the library exists
        meme_text, meme_names = knowledge.meme_block(rng) if mode and mode["key"] == "comedy" else ("", [])
        mode_block += meme_text
        if no_humans_object and mode and mode["key"] == "object_only":
            mode_block += ("NO PEOPLE in this batch: no person, face, hand, finger or silhouette anywhere on screen - "
                           "objects, places, light and sound only. Don't name people in any shot field.\n")
        mode_fields = (
            f'  "mode": "{mode["key"]}",\n'
            f'  "mode_plan": the mode\'s fill-in template as an object (every field, one short phrase each; '
            f'format_from_library = the format above; add "voiceover_line": the one '
            f'spoken line of at most 12 words, or "" if the pictures carry it),\n' if mode else "")
        user = BATCH_TEMPLATE.format(
            brief=brief.text, brief_read_block=brief_read_block, product_block=product_block,
            insights_block=insights_block, history_block=history_block, n=size, lens=lens, lens_kind=lens_kind, wildcard=wildcard,
            mode_block=mode_block, mode_fields=mode_fields,
            shots_spec="exactly 1 shot (one continuous ~5 s shot)" if shots == 1 else
                       f"{shots} shots of ~5 s each (~{shots * 5} s total, stitched together)",
            subject_hint=" (keep it to ~10 words: a reference photo locks the product's look)" if product_description else "",
        )
        with tracer.step(
            f"generate-prompts-batch-{i + 1}",
            model=model or llm.DEFAULT_MODEL,
            inputs={"mode": mode["key"] if mode else None, "lens": lens, "lens_kind": lens_kind, "wildcard": wildcard,
                    "n": size, "shots": shots, "memes": meme_names,
                    "has_insights": bool(insights), "craft_guide": bool(guide)},
            prompt=user,
        ) as st:
            raw = await llm.complete_json(user, system=system, model=model, step=st, label="generate-prompts")
            if isinstance(raw, dict):  # tolerate {"prompts": [...]}
                raw = next((v for v in raw.values() if isinstance(v, list)), [])
            out: list[PromptCandidate] = []
            for item in raw[:size]:
                try:
                    c = candidate_from_item(item, shots, lens, mode["key"] if mode else "")
                    if c is not None:
                        out.append(c)
                except (KeyError, TypeError, ValueError):
                    continue
            st.output(count=len(out))
            return out

    # Batches run in parallel and the slowest one sets the pace (62-329 s observed). After `batch_timeout_s`, keep
    # what has arrived and drop the stragglers - but always wait for at least `min_batches` (or all, if fewer).
    tasks = [asyncio.create_task(one_batch(i)) for i in range(n_batches)]
    done, pending = await asyncio.wait(tasks, timeout=batch_timeout_s)
    need = min(min_batches or max(3, n_batches // 2), n_batches)
    while pending and sum(1 for t in done if not t.exception()) < need:
        more, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        done |= more
    if pending:
        say(f"  ! {len(pending)} prompt batch(es) still running after {batch_timeout_s:.0f} s - dropped to save time")
        for t in pending:
            t.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
    candidates: list[PromptCandidate] = []
    for t in tasks:  # keep batch order so ids are stable
        if t not in done:
            continue
        if t.exception():
            say(f"  ! prompt batch failed: {t.exception()}")
            continue
        candidates.extend(t.result())
    for idx, c in enumerate(candidates, 1):
        c.id = f"p{idx:02d}"
    if not candidates:
        raise RuntimeError("no prompts generated - check FAL_KEY and the LLM model id")
    return candidates
