# Harness

```
brief.md ──► insights (scraper) ──► generate 50 prompts ──► prompt judge ──► top 10 ──► render on M video models ──► video judge ──► final.mp4 + traces.json
```

## Run

```bash
cp .env.example .env            # add FAL_KEY
uv run noslop briefs/01-ep-133.md                     # full run
uv run noslop briefs/*.md --skip-video                # prompts + judging only (cheap)
uv run noslop briefs/02-nike.md -n 30 -k 5 -m seedance-2.5,kling-v4,veo-3.1
```

All LLM calls go through fal's `openrouter/router` (default `anthropic/claude-opus-5.5`, override with `--llm-model` or `NOSLOP_LLM_MODEL`), so `FAL_KEY` is the only key needed.

Video models (`-m`, preferred first): `minimax-h3`, `wan-3.0`, `kling-v4`, `veo-3.1`, `seedance-2.5`. Add more in `src/noslop/video.py`, including the price.

## Cost (we have ~$150 of fal credit total)

Estimates for 10 clips of about 6.6 s on average:

| model | `-q draft` | `-q hd` |
|---|---|---|
| minimax-h3 | $4 (768p) | $9 (2K) |
| wan-3.0 | $7 (720p) | $13 (1080p) |
| kling-v4 | $10 (720p) | $16 (1080p) |
| seedance-2.5 | $15 (480p) | $31 (720p) |
| veo-3.1 | $25 | $25 |

- **Default** (`-m minimax-h3,kling-v4 -q draft -k 10`): about $14 per brief, plus about $1 of LLM.
- **`--budget 15`**: the run is aborted before rendering if the estimate is higher. Raise the flag deliberately.
- **`outputs/spend.jsonl`**: logs every run. The total so far is printed each time.
- **`--skip-video`**: LLM only, about $1. Use it while iterating on prompts and rubrics.

Suggested split: about $30 for development renders (use `-k 3`), and keep **$60 or more in reserve for the hidden briefs**.

## Product reference photo (step 0)

The harness fetches the `URL:` in the brief and collects candidate images from the page's meta tags, JSON-LD and `<img>` tags. It drops tiny and banner-shaped images and collapses duplicates. A vision LLM (`openrouter/router/vision`) then picks the cleanest product shot and describes it. That description goes into prompt generation, and the photo is uploaded to fal storage.

Renders then use each model's **reference-to-video** endpoint, at the same price as text-to-video. The photo guides what the product looks like but is *not* forced as the first frame, so every creative angle still works.

- The choice is cached in `outputs/<brief>/product/`. Use `--refresh-product` to re-scrape.
- If there's no URL, the page is blocked, or the vision model finds no suitable product (e.g. an app), the run falls back to plain text-to-video.
- `--product-image path.jpg` uses your own photo. `--no-product-ref` turns the step off.

## Freshness across runs

The shortlisted concepts from every run are appended to `outputs/<brief>/concept_history.jsonl`. The 40 most recent are passed to the generator as "do not reuse". `--no-history` turns this off.

## Output

```
outputs/<brief>/final.mp4          # latest winner (the file to submit)
outputs/<brief>/traces.json        # its trace
outputs/<brief>/runs/<run_id>/     # prompts.json, prompt_scores.json, shortlist.json, videos.json, video_scores.json, videos/ (gitignored)
```

## Plugging in your part

| Part | Where | Contract |
|---|---|---|
| Prompt rubric | `rubrics/prompt_rubric.md` | The default judge scores every bullet 1-10 and averages them. Editing the file changes the rubric. |
| Prompt judge | `--prompt-judge mymod:MyJudge` | `async judge(brief, candidates, tracer) -> list[PromptScore]`. See `src/noslop/judges.py`. |
| Video judge | `--video-judge mymod:MyJudge` | `async judge(brief, videos, candidates, prompt_scores, tracer) -> list[VideoScore]`. `videos[i].local_path` is the mp4. The default only passes the prompt score through. |
| Scraper | `insights/_global.md`, `insights/<brief-slug>.md` | Markdown notes injected into prompt generation. See `insights/README.md`. |

Inside a judge, wrap model calls in `with tracer.step("name", model=..., prompt=...) as st:` and call `st.tool_call(...)` so they show up in `traces.json`.
