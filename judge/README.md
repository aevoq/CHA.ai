# Prompt judge

Scores AI video-ad prompts against [`rubric.md`](rubric.md) and returns the top 2 as text files.

## Setup

```bash
cp .env.example .env   # then fill in GEMINI_API_KEY and/or FAL_KEY
```

No dependencies beyond Python 3.10+.

## Run

```bash
python -m judge --brief briefs/02-nike.md --prompts path/to/prompts/ --out outputs/judge/nike
# --prompts accepts folders (all *.txt and *.md inside, except README*) and/or individual files
# --provider gemini|fal overrides JUDGE_PROVIDER
# --guidance notes.md   optional judging guidance (see below)
```

## Guidance file (optional)

Pass `--guidance path/to/notes.md` (or set `JUDGE_GUIDANCE` in `.env`) with suggestions and
decisions for judging the current prompts. The rubric is still the baseline; the guidance
edits it on top. It can add brand-specific slop markers, change how a criterion is read,
add its own hard fails (`HFG`), or change weights if it explicitly asks for that. It can't
change the output format, the 1–5 scale, the brief-fit gate or the exact-copy rule. Guidance
about the finished video is read as "what the prompt must direct". The judge lists how it
applied each point in `guidance_applied`. With no guidance file it runs on the rubric alone.

Example:

```markdown
- Nike: penalise athlete-hero slow-mo montages as slop.
- Prefer prompts that use code overlays for any text; treat in-scene text as a hard fail.
- Weights: feasibility 20, surprise 10 (keep others).
```

From Python:

```python
from judge import run_judge
result = run_judge("briefs/02-nike.md", ["prompts/"], "outputs/judge/nike")
```

## Strict scoring

The rubric's calibration section makes the judge strict: scores need evidence quoted from the
prompt, 5s are rare, and doubt means the lower score. A typical competent prompt should land
around **70/100**. If a batch of 4 or more comes back with a median more than 8 points off
the target, the judge re-checks its scores once (`JUDGE_TARGET_MEDIAN`,
`JUDGE_CALIBRATION_TOLERANCE`, `JUDGE_RECALIBRATE=0` or `--no-recalibrate` to turn it off).

## Feedback and coaching

Every prompt gets a Markdown feedback file with a reason for each criterion score. The top 3
qualifying scorers (`JUDGE_COACH_TOP`, `--coach-top`, 0 = off) also get a full improvement
plan from one extra LLM call: what to keep, prioritised fixes with example rewrites, a revised
timed beat plan, model risks with workarounds, and projected scores. Coaching is advice only;
`best_*.txt` stay exact copies.

## Outputs (in `--out`)

| File | Contents |
|---|---|
| `best_1.txt`, `best_2.txt` | Winning prompts, byte-for-byte copies of the submitted files |
| `judge_result.json` | Rubric output JSON (every prompt, scores, reasons, top2) |
| `best_report.txt` | Human-readable summary of the winners |
| `feedback/index.md` | Leaderboard, calibration, winners, slop baseline, links to each prompt's feedback |
| `feedback/<prompt>.md` | Per-prompt feedback: score table with reasons, strengths, failures, fix; full improvement plan for the top scorers |
| `judge_trace.json` | System/user prompts, raw LLM output and timings, for `traces.json` |

## How it splits the work

- **LLM** (Gemini or fal any-llm): slop baseline, hard fails, 1–5 scores, reasons, creative direction and near-duplicates.
- **Code** (exact): the weighted score, the hard-fail and brief-fit < 3 gates, tie-breaks (Fit → Orig → Ad), near-duplicate skipping for #2 and the file copies. The LLM never writes the winning prompt text, so it can't alter it.

If the model returns bad JSON or misses a file, the judge retries (3 attempts).
