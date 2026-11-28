"""Pre-render critic: deterministic checks from the prompting research, run on every shot spec.

Free (no LLM). Each issue costs the prompt PENALTY points on top of whatever the prompt
judge scored, so the shortlist favours specs that follow the rules. Works with any judge.
"""

from __future__ import annotations

import json
import re

from .trace import Tracer
from .types import PromptCandidate, PromptScore

PENALTY = 0.4
MAX_PENALTY = 2.0
HYPE = re.compile(
    r"\b(stunning|beautiful|cinematic|epic|masterpiece|breathtaking|gorgeous|amazing|incredible|awe-?inspiring|"
    r"8k|4k|ultra[- ]?realistic|hyper[- ]?realistic|photo[- ]?realistic|award[- ]winning|high[- ]quality)\b", re.I)
MOVES = ["static", "locked-off", "push-in", "push in", "pull back", "pull-back", "pan", "dolly", "tracking", "crane",
         "overhead", "handheld", "orbit", "zoom", "tilt", "whip"]
SOUND = re.compile(r"\b(sfx|ambient|ambience|music|dialogue|silence|silent|foley)\b|\"", re.I)
NEGATIVE = re.compile(r"\b(no|not|never|without|avoid)\b", re.I)


def check(c: PromptCandidate) -> list[str]:
    s = c.scene
    issues: list[str] = []
    hype = sorted({m.group(0).lower() for m in HYPE.finditer(c.prompt)})
    if hype:
        issues.append(f"hype words: {', '.join(hype)}")
    move = s.get("camera_move", "").lower()
    n_moves = sum(1 for m in MOVES if re.search(rf"\b{re.escape(m)}\b", move))
    if n_moves != 1:
        issues.append(f"camera_move should name exactly one move (found {n_moves}: {move!r})")
    words = len(c.prompt.split())
    beats = json.loads(s["beats"]) if s.get("beats") else []
    if words > (130 if beats else 100):
        issues.append(f"too long: {words} words")
    if len(beats) > 3:
        issues.append(f"{len(beats)} beats (max 3)")
    if not SOUND.search(s.get("audio", "")):
        issues.append("audio not stated with SFX/Ambient/music/dialogue labels")
    if "music" not in s.get("audio", "").lower():
        issues.append("audio doesn't say whether there is music (write 'No music.' if none)")
    quoted = re.findall(r'"([^"]+)"', " ".join(v for k, v in s.items() if k not in ("audio", "beats")))
    if any(len(q.split()) > 2 for q in quoted):
        issues.append("asks the model to render >2 words of text")
    try:
        seen = float(s.get("product_visible_s", "0"))
        if seen > 2.0:
            issues.append(f"product first visible at {seen:g}s (brand should land by 2s)")
    except ValueError:
        pass
    if not s.get("consequence"):
        issues.append("no visible consequence for the action")
    negs = len(NEGATIVE.findall(" ".join(v for k, v in s.items() if k != "audio")))
    if negs > 2:
        issues.append(f"{negs} negative phrasings (say what you want instead)")
    return issues


def apply(candidates: list[PromptCandidate], scores: list[PromptScore], tracer: Tracer) -> list[PromptScore]:
    """Subtract a penalty per issue from each judged prompt; record everything in the trace."""
    by_id = {c.id: c for c in candidates}
    report = {}
    with tracer.step("critic-checks", inputs={"penalty_per_issue": PENALTY, "max_penalty": MAX_PENALTY}) as st:
        for sc in scores:
            c = by_id.get(sc.prompt_id)
            if c is None:
                continue
            issues = check(c)
            pen = min(MAX_PENALTY, PENALTY * len(issues))
            report[sc.prompt_id] = {"issues": issues, "penalty": pen, "judge_score": sc.score}
            if pen:
                sc.breakdown["critic_penalty"] = -pen
                sc.score = round(sc.score - pen, 3)
                sc.notes = (sc.notes + " | critic: " + "; ".join(issues)).strip(" |")
        st.output(report=report)
    return scores
