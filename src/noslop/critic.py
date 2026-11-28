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
MOVES = [("static", "locked-off", "locked off"), ("push-in", "push in"), ("pull back", "pull-back"), ("pan",),
         ("dolly",), ("tracking",), ("crane",), ("overhead", "top-down"), ("handheld",), ("orbit",), ("zoom",),
         ("tilt",), ("whip",)]  # synonym groups: one group = one move
SOUND = re.compile(r"\b(sfx|ambient|ambience|music|dialogue|silence|silent|foley)\b|\"", re.I)
HUMAN = re.compile(r"\b(person|people|man|men|woman|women|boy|girl|kid|kids|child|children|teen\w*|toddler|baby|"
                   r"he|she|him|her|his|they|someone|crowd|audience|customer|barista|driver|runner|player|athlete|chef|"
                   r"worker|vendor|producer|musician|dj|dancer|student|founder|mum|dad|grandma|grandpa|friend|couple|"
                   r"hand|hands|finger|fingers|face|faces|arm|arms|foot|feet|leg|legs|silhouette|figure|figures|"
                   r"sock|socks|glove|gloves|sleeve|sleeves|wearing|worn|wears)\b", re.I)


def has_humans(c) -> bool:
    """True if any shot puts a person (or a body part) on screen, judged from the shot specs."""
    shots = c.shots or [{"scene": c.scene}]
    return any(HUMAN.search(" ".join(str(sh["scene"].get(k, "")) for k in ("subject", "action", "beats", "consequence",
                                                                          "context", "framing", "final_frame")))
               for sh in shots)


SCREEN = re.compile(r"\b(screen|laptop|monitor|phone|tablet|app|notes?|notepad|document|summary|transcript|ui|"
                    r"dashboard|email|inbox|calendar|slide)s?\b", re.I)
SCREEN_SAFE = re.compile(r"\b(blur\w*|out of focus|soft focus|soft and out|defocus\w*|bokeh|abstract|shapes?|blocks?|"
                         r"unreadable|angled away|from behind|faces? away|glow|silhouett\w*)\b", re.I)
NO_MOTION = re.compile(r"\b(barely (moves?|moving|forward)|nearly (still|in place|motionless)|stays? (still|in place|put)|"
                       r"motionless|stands? still|not moving|doesn'?t move|does not move|frozen in place)\b", re.I)
NEGATIVE = re.compile(r"\b(no|not|never|without|avoid)\b", re.I)


def check_shot(scene: dict, prompt: str) -> list[str]:
    """Research checks for one shot spec."""
    issues: list[str] = []
    hype = sorted({m.group(0).lower() for m in HYPE.finditer(prompt)})
    if hype:
        issues.append(f"hype words: {', '.join(hype)}")
    move = scene.get("camera_move", "").lower()
    n_moves = sum(1 for g in MOVES if any(re.search(rf"\b{re.escape(m)}\b", move) for m in g))
    if n_moves != 1:
        issues.append(f"camera_move should name exactly one move (found {n_moves}: {move!r})")
    beats = json.loads(scene["beats"]) if scene.get("beats") else []
    words = len(prompt.split())
    if words > (120 if beats else 90):
        issues.append(f"too long: {words} words")
    if len(beats) > 3:
        issues.append(f"{len(beats)} beats (max 3)")
    audio = scene.get("audio", "")
    if not SOUND.search(audio):
        issues.append("audio not stated with SFX/Ambient/music/dialogue labels")
    if "music" not in audio.lower():
        issues.append("audio doesn't say whether there is music (write 'No music.' if none)")
    quoted = re.findall(r'"([^"]+)"', " ".join(v for k, v in scene.items() if k not in ("audio", "beats")))
    if any(len(q.split()) > 2 for q in quoted):
        issues.append("asks the model to render >2 words of text")
    if not scene.get("consequence"):
        issues.append("no visible consequence for the action")
    negs = len(NEGATIVE.findall(" ".join(v for k, v in scene.items() if k != "audio")))
    if negs > 2:
        issues.append(f"{negs} negative phrasings (say what you want instead)")
    return issues


def check(c: PromptCandidate) -> list[str]:
    shots = c.shots or [{"n": 1, "scene": c.scene, "prompt": c.prompt}]
    issues: list[str] = []
    for sh in shots:
        pre = f"shot {sh['n']}: " if len(shots) > 1 else ""
        issues += [pre + i for i in check_shot(sh["scene"], sh["prompt"])]
    try:
        seen = float(shots[0]["scene"].get("product_visible_s", "0"))
        if seen > 2.0:
            issues.append(f"product first visible at {seen:g}s (brand should land by 2s)")
    except ValueError:
        pass
    for sh in shots:
        txt = " ".join(str(sh["scene"].get(k, "")) for k in ("subject", "action", "beats", "consequence", "context",
                                                             "framing", "final_frame", "guard"))
        if SCREEN.search(txt) and not SCREEN_SAFE.search(txt):
            pre = f"shot {sh['n']}: " if len(shots) > 1 else ""
            issues.append(pre + "screen/notes on camera with no blur or abstract-UI cue - readable text renders as gibberish")
    hook = shots[0]["scene"]

    hook_text = " ".join(str(hook.get(k, "")) for k in ("action", "beats", "consequence"))
    if NO_MOTION.search(hook_text):
        issues.append("hook (shot 1) is defined by NOT moving - open on clear motion")
    if len(shots) > 1:
        if c.twist and "on screen:" not in c.twist:
            issues.append("twist isn't tied to a shot that shows it")
        if len(shots) > 4:
            issues.append(f"{len(shots)} shots (max 4)")
        if not 12 <= c.duration_s <= 18:
            issues.append(f"total {c.duration_s}s (aim for ~15s)")
        if any("music" in sh["scene"].get("audio", "").lower() and "no music" not in sh["scene"].get("audio", "").lower()
               for sh in shots):
            issues.append("music inside a stitched shot will jump at the cuts")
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
            # length is a style rule: half weight, so it breaks near-ties instead of overturning the judge
            pen = min(MAX_PENALTY, sum(PENALTY * (0.5 if "too long" in i else 1.0) for i in issues))
            report[sc.prompt_id] = {"issues": issues, "penalty": pen, "judge_score": sc.score}
            if pen:
                sc.breakdown["critic_penalty"] = -pen
                sc.score = round(sc.score - pen, 3)
                sc.notes = (sc.notes + " | critic: " + "; ".join(issues)).strip(" |")
        st.output(report=report)
    return scores
