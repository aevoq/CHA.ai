
"""Contrast hits vs baseline and write the prompt files the harness consumes."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from llm import ask_json, synth_model

CATEGORICAL = ["hook_type", "pacing", "format"]


def lift_table(analyses: list[dict]) -> dict[str, list[dict]]:
    """For each categorical feature value: share among hits vs baseline. Lift > 1 = more common in hits."""
    hits = [a for a in analyses if a.get("tier") == "hit"]
    base = [a for a in analyses if a.get("tier") == "baseline"]
    out = {}
    for feat in CATEGORICAL:
        h = Counter(str(a.get(feat, "unknown")).lower().strip() for a in hits)
        b = Counter(str(a.get(feat, "unknown")).lower().strip() for a in base)
        rows = []
        for val in set(h) | set(b):
            hs = h[val] / max(len(hits), 1)
            bs = b[val] / max(len(base), 1)
            rows.append({"value": val, "hit_share": round(hs, 2), "baseline_share": round(bs, 2),
                         "lift": round((hs + 0.02) / (bs + 0.02), 2), "n_hit": h[val], "n_base": b[val]})
        out[feat] = sorted(rows, key=lambda r: -r["lift"])
    # duration buckets
    def bucket(d):
        if not d: return "unknown"
        return "<15s" if d < 15 else "15-30s" if d < 30 else "30-60s" if d < 60 else "60-120s" if d < 120 else "120s+"
    h = Counter(bucket(a.get("duration_s")) for a in hits)
    b = Counter(bucket(a.get("duration_s")) for a in base)
    out["duration"] = [{"value": k, "n_hit": h[k], "n_base": b[k]} for k in ["<15s", "15-30s", "30-60s", "60-120s", "120s+", "unknown"]]
    return out


def _compact(a: dict) -> dict:
    keep = ["key", "tier", "format", "hook_type", "hook", "structure", "pacing", "tone", "visual_style", "audio",
            "on_screen_text", "emotional_payload", "share_trigger", "brand_integration", "what_viewers_praised",
            "steal_this", "weaknesses", "confidence"]
    return {k: a.get(k) for k in keep}


SYNTH_PROMPT = """You are writing the craft guide for an automated system that turns a promotional brief into a short video.
Below are structured breakdowns of real posts, labelled HIT (over-performed vs. peers on reach, follower-relative
reach and engagement) or BASELINE (under-performed in the same search/venue), plus a lift table.

Your job is CONTRAST, not summary: a pattern that appears equally in hits and baselines is NOT a principle.
Cite evidence by post key. Prefer specific, executable rules ("show the product's effect before the product")
over vague ones ("be engaging"). Low-confidence breakdowns count for less.

LIFT TABLE
{lift}

HITS ({n_hit})
{hits}

BASELINES ({n_base})
{base}

Return ONLY a JSON object:
{{
  "principles": [{{"rule": "...", "why": "...", "evidence": ["key", "..."], "strength": "strong|moderate|tentative"}}],
  "hook_patterns": [{{"name": "...", "how": "exactly what to do in the first 3 seconds", "example_keys": ["..."]}}],
  "formats": [{{"name": "...", "description": "...", "why_it_works": "...", "steal_this": "...",
               "fits_briefs_like": "...", "visual_recipe": "palette / motion / type / framing",
               "audio_recipe": "...", "example_keys": ["..."]}}],
  "anti_patterns": [{{"pattern": "...", "why_it_fails": "...", "seen_in": ["..."]}}],
  "critic_rubric": [{{"criterion": "...", "question_for_judge": "a yes/no or A-vs-B question", "weight": 1-3}}],
  "open_questions": ["things the data could not settle"]
}}
Aim for 8-12 principles, 5-8 hook patterns, 8-15 formats (as different from each other as possible),
6-10 anti-patterns, 5-7 rubric criteria. Include distinctiveness as a rubric criterion.
Keep every string under 40 words. Never put double quotes inside string values (use single quotes instead).
Output must be valid JSON: no comments, no trailing commas, no text before or after the object."""


def synthesize(analyses: list[dict], out_dir: Path, max_per_tier: int = 80) -> dict:
    hits = [_compact(a) for a in analyses if a.get("tier") == "hit"][:max_per_tier]
    base = [_compact(a) for a in analyses if a.get("tier") == "baseline"][:max_per_tier]
    if not hits:
        raise SystemExit("No analysed hits - run collect/analyse first.")
    lift = lift_table(analyses)
    prompt = SYNTH_PROMPT.format(lift=json.dumps(lift, indent=1), n_hit=len(hits), n_base=len(base),
                                 hits=json.dumps(hits, ensure_ascii=False), base=json.dumps(base, ensure_ascii=False))
    out_dir.mkdir(parents=True, exist_ok=True)
    guide = ask_json(prompt, model=synth_model(), max_tokens=16000, raw_path=out_dir / "synth_raw.txt")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "guide.json").write_text(json.dumps(guide, indent=2, ensure_ascii=False))
    (out_dir / "lift_table.json").write_text(json.dumps(lift, indent=2))
    (out_dir / "format_library.json").write_text(json.dumps(guide.get("formats", []), indent=2, ensure_ascii=False))
    (out_dir / "craft_guide.md").write_text(render_craft_prompt(guide))
    (out_dir / "critic_rubric.md").write_text(render_rubric(guide))
    print(f"wrote craft_guide.md, critic_rubric.md, format_library.json, guide.json, lift_table.json -> {out_dir}")
    return guide


def render_craft_prompt(g: dict) -> str:
    """System-prompt section for the ideation / scripting stages."""
    L = ["# Craft guide: what makes short promo videos work",
         "_Derived from contrasting over-performing posts with under-performing peers. "
         "Use these as moves to choose from, not a checklist to satisfy; never let them push every video "
         "towards the same shape._", "", "## Principles"]
    for p in g.get("principles", []):
        L.append(f"- **{p['rule']}** ({p.get('strength', '?')}) — {p.get('why', '')}")
    L += ["", "## Hook patterns (first 3 seconds)"]
    for h in g.get("hook_patterns", []):
        L.append(f"- **{h['name']}**: {h.get('how', '')}")
    L += ["", "## Format library (pick one that fits the brief; don't repeat the last few runs')"]
    for f in g.get("formats", []):
        L.append(f"- **{f['name']}** — {f.get('description', '')} *Steal:* {f.get('steal_this', '')} "
                 f"*Fits:* {f.get('fits_briefs_like', '')} *Look:* {f.get('visual_recipe', '')} "
                 f"*Sound:* {f.get('audio_recipe', '')}")
    L += ["", "## Avoid (common in under-performers)"]
    for a in g.get("anti_patterns", []):
        L.append(f"- {a['pattern']} — {a.get('why_it_fails', '')}")
    return "\n".join(L) + "\n"


def render_rubric(g: dict) -> str:
    """Prompt section for the pairwise judge."""
    L = ["# Judge rubric (pairwise: which of A or B is better on each criterion?)", ""]
    for r in g.get("critic_rubric", []):
        L.append(f"- **{r['criterion']}** (weight {r.get('weight', 1)}): {r.get('question_for_judge', '')}")
    L += ["", "Answer per criterion with A, B or tie and one concrete sentence of reasoning. "
          "Judge each pair twice with A/B swapped; disagreement counts as a tie."]
    return "\n".join(L) + "\n"
