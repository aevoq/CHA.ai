"""Markdown feedback files: feedback/index.md plus one feedback/<prompt>.md per prompt."""
from __future__ import annotations

import re
from pathlib import Path

CRITERIA = ["originality", "surprise", "brief_fit", "ad_strength", "directability", "feasibility"]
LABEL = {"originality": "A. Originality", "surprise": "B. Surprise", "brief_fit": "C. Brief fit",
         "ad_strength": "D. Ad strength", "directability": "E. Directability", "feasibility": "F. Feasibility"}
SHORT = {"originality": "Orig", "surprise": "Surp", "brief_fit": "Fit",
         "ad_strength": "Ad", "directability": "Dir", "feasibility": "Feas"}


def feedback_name(file: str) -> str:
    stem = Path(file).stem if "/" not in file else file.rsplit(".", 1)[0]
    return re.sub(r"[^A-Za-z0-9._-]+", "__", stem) + ".md"


def _cell(text) -> str:
    return str(text if text is not None else "").replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def _fmt(n) -> str:
    return str(int(n)) if float(n) == int(n) else f"{n:g}"


def _fence(text: str) -> str:
    ticks = "````"
    while ticks in text:
        ticks += "`"
    return f"{ticks}text\n{text.rstrip()}\n{ticks}"


def status_of(r: dict, top_by_file: dict) -> str:
    if r["file"] in top_by_file:
        t = top_by_file[r["file"]]
        return f"Winner #{t['rank']} → `{t['output_file']}`"
    if r["disqualified"]:
        return "Disqualified: " + "; ".join(r["hard_fails"])
    if r["scores"]["brief_fit"] < 3:
        return f"Excluded: brief fit {r['scores']['brief_fit']} < 3"
    if r.get("skipped_as_duplicate_of"):
        return f"Skipped: near-duplicate of {r['skipped_as_duplicate_of']}"
    return "Qualified, not selected"


def _prompt_md(r: dict, rank: int, total: int, result: dict, prompt_text: str) -> str:
    weights = result["weights"]
    top_by_file = {t["file"]: t for t in result["top2"]}
    L = [f"# Feedback: {r['file']}", "",
         f"**Score: {_fmt(r['weighted'])}/100** · Rank {rank} of {total} · {status_of(r, top_by_file)}", ""]
    if r["file"] in top_by_file:
        L += [f"> **Why chosen:** {top_by_file[r['file']]['why_chosen']}", ""]

    L += ["## Scores and why", "",
          "| Criterion | Score | Weight | Points | Why this score |", "|---|---|---|---|---|"]
    reasons = r.get("score_reasons") or {}
    for c in CRITERIA:
        pts = r["scores"][c] / 5 * weights[c]
        L.append(f"| {LABEL[c]} | {r['scores'][c]}/5 | {_fmt(weights[c])} | {_fmt(round(pts, 1))} | {_cell(reasons.get(c, ''))} |")
    lost = sorted(CRITERIA, key=lambda c: -(5 - r["scores"][c]) / 5 * weights[c])
    biggest = [c for c in lost if r["scores"][c] < 5][:2]
    if biggest:
        L += ["", "Most points lost on: " + ", ".join(
            f"**{LABEL[c]}** (−{_fmt(round((5 - r['scores'][c]) / 5 * weights[c], 1))})" for c in biggest)]
    L.append("")

    if r["hard_fails"]:
        L += ["## Hard fails", ""] + [f"- {h}" for h in r["hard_fails"]] + [""]
    if r["strengths"]:
        L += ["## What works", ""] + [f"- {s}" for s in r["strengths"]] + [""]
    if r["failures"]:
        L += ["## What costs points", ""] + [f"- {f}" for f in r["failures"]] + [""]
    L += ["## Slop markers", ""] + ([f"- {s}" for s in r["slop_markers"]] or ["None found."]) + [""]
    if r["fix"]:
        L += ["## Quick fix", "", r["fix"], ""]

    co = r.get("coaching")
    if co:
        L += ["## How to make this prompt better", "",
              "*This prompt is one of the highest scorers, so it gets a full improvement plan. "
              "These are suggestions only: the `best_*.txt` files keep the prompt exactly as submitted.*", ""]
        if co.get("headline"):
            L += [f"**Biggest lever:** {co['headline']}", ""]
        if co.get("keep"):
            L += ["### Keep (don't lose these)", ""] + [f"- {k}" for k in co["keep"]] + [""]
        if co.get("priority_fixes"):
            L += ["### Priority fixes", ""]
            for i, f in enumerate(co["priority_fixes"], 1):
                crit = f.get("criterion", "")
                head = LABEL.get(crit, crit)
                gain = f.get("est_points_gained")
                L.append(f"{i}. **{head}**" + (f" (est. +{_fmt(gain)} pts)" if gain else ""))
                if f.get("problem"):
                    L.append(f"   - Problem: {f['problem']}")
                if f.get("change"):
                    L.append(f"   - Change: {f['change']}")
                if f.get("example_rewrite"):
                    L += ["   - Example rewrite:", "", "     > " + str(f["example_rewrite"]).replace("\n", "\n     > "), ""]
            L.append("")
        if co.get("beat_plan"):
            L += ["### Revised beat plan", ""] + [f"- {b}" for b in co["beat_plan"]] + [""]
        if co.get("model_risks"):
            L += ["### Model risks and workarounds", "", "| Risk | Workaround |", "|---|---|"]
            L += [f"| {_cell(m.get('risk'))} | {_cell(m.get('workaround'))} |" for m in co["model_risks"]] + [""]
        ps = co.get("projected_scores")
        if ps:
            L += ["### Projected after fixes", "",
                  " · ".join(f"{SHORT[c]} {r['scores'][c]}→{ps[c]}" for c in CRITERIA),
                  "", f"**{_fmt(r['weighted'])} → {_fmt(co['projected_weighted'])}/100** (judge's estimate, same strict standard)", ""]

    L += ["## Prompt as submitted", "", _fence(prompt_text), ""]
    return "\n".join(L)


def write_feedback(out_dir: Path, result: dict, prompt_texts: dict[str, str]) -> Path:
    fb = out_dir / "feedback"
    fb.mkdir(parents=True, exist_ok=True)
    for old in fb.glob("*.md"):
        old.unlink()
    results = result["results"]
    total = len(results)
    top_by_file = {t["file"]: t for t in result["top2"]}

    names: dict[str, str] = {}  # prompt file -> unique feedback file name
    for r in results:
        n, i = feedback_name(r["file"]), 2
        while n in names.values() or n == "index.md":
            n = feedback_name(r["file"])[:-3] + f"_{i}.md"
            i += 1
        names[r["file"]] = n
    for rank, r in enumerate(results, 1):
        (fb / names[r["file"]]).write_text(
            _prompt_md(r, rank, total, result, prompt_texts.get(r["file"], "")), encoding="utf-8")

    cal = result.get("calibration") or {}
    L = ["# Judge feedback", ""]
    if result.get("brief_summary"):
        L += [f"**Brief:** {result['brief_summary']}", ""]
    if result.get("no_winner_reason"):
        L += [f"> {result['no_winner_reason']}", ""]
    if cal:
        line = (f"**Calibration:** median {_fmt(cal['median_final'])} across {total} prompts "
                f"(target ≈ {_fmt(cal['target_median'])}).")
        if cal.get("recalibrated"):
            line += f" First pass median was {_fmt(cal['median_first_pass'])}; the judge re-checked its scores once."
        L += [line, ""]

    L += ["## Winners", ""]
    if result["top2"]:
        for t in result["top2"]:
            r = next(x for x in results if x["file"] == t["file"])
            L.append(f"{t['rank']}. [{t['file']}]({names[t['file']]}) → `{t['output_file']}`, "
                     f"**{_fmt(r['weighted'])}/100**. {t['why_chosen']}")
    else:
        L.append("None.")
    L.append("")

    L += ["## Leaderboard", "",
          "| # | Prompt | Score | " + " | ".join(SHORT[c] for c in CRITERIA) + " | Status |",
          "|---|---|---|" + "---|" * len(CRITERIA) + "---|"]
    for rank, r in enumerate(results, 1):
        mark = " ★" if r.get("coaching") else ""
        L.append(f"| {rank} | [{_cell(r['file'])}]({names[r['file']]}){mark} | {_fmt(r['weighted'])} | "
                 + " | ".join(str(r["scores"][c]) for c in CRITERIA)
                 + f" | {_cell(status_of(r, top_by_file))} |")
    L += ["", "★ = coached: its feedback file has a full improvement plan.", "",
          "Weights: " + " · ".join(f"{SHORT[c]} {_fmt(result['weights'][c])}" for c in CRITERIA), ""]

    if result.get("guidance_file"):
        L += ["## Guidance applied", "", f"From `{result['guidance_file']}`:", ""]
        L += [f"- {g}" for g in result.get("guidance_applied", [])] or ["- (none reported)"]
        L.append("")
    if result.get("slop_baseline"):
        L += ["## Slop baseline for this brief", ""] + [f"- {s}" for s in result["slop_baseline"]] + [""]
    (fb / "index.md").write_text("\n".join(L), encoding="utf-8")
    return fb
