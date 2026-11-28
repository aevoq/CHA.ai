# Harness

```
brief.md ─► product photo + brief read ─► 20 storyboards (3 shots × ~5 s) ─► prompt judge + critic ─► top 3
          ─► render shots in sequence (each conditioned on the previous shot's last frame) ─► stitch ~15 s
          ─► video judge ─► voice-over + end card ─► final.mp4 + traces.json
```

**Kling renders the storyboard in one call (multi-shot, the default).** Kling v4's `multi_prompt` takes a prompt and a length for each shot and returns **one video with real cuts**. That keeps one world (character, location, light), continuous native audio, and needs a single render of about 3–4 minutes.
- Each shot prompt is limited to 512 characters, so `compact_prompt` drops the least important parts first: the repeated camera cue, the guard, the shared look on later shots, then the final frame and the context.
- The product photo and logo are passed as references.
- If the multi-shot call fails, the shots are rendered separately instead. `--no-multishot` forces separate shots.

**Storyboards** (`--shots 3`, the default; `--shots 1` gives single-shot ads):
- Shot 1 is the hook and uses the product photo as a reference.
- A **cut** shot uses the product photo *and* the previous shot's last frame as references: new angle, same character, setting and look.
- A **continue** shot starts from the previous shot's last frame (image-to-video; on Kling, reference-to-video with a start frame, so it keeps the product photo too).
- Each shot gets one retry. ffmpeg stitches the shots with 40 ms audio fades at each cut.
- Shots contain no music, because separately generated music would jump at every cut. The voice-over is added in finishing.

## Run

```bash
cp .env.example .env            # add FAL_KEY
uv run noslop briefs/01-ep-133.md                     # full run
uv run noslop briefs/*.md --skip-video                # prompts + judging only (cheap)
uv run noslop briefs/02-nike.md -n 30 -k 5 -m seedance-2.5,kling-v4,veo-3.1
```

**Hidden briefs (20-minute window):** pass all of them in one command. They run in parallel, and each output line is tagged with its brief.

```bash
uv run noslop briefs/hidden-1.md briefs/hidden-2.md -k 1 -m kling-v4 --budget 4
```

**People or no people:** `-k 2 --human-mix` makes one video with people and one with **no people at all**. The object-only batch is told to show no person, face or hand, and the shortlist checks each storyboard's shots for people. The web app has a checkbox for this.

**How many videos:** there is no video judge, so the harness renders exactly the videos you ask for with `-k` (default 1) and finishes every one (`final.mp4`, `final_2.mp4`, ...). Rendering more and picking one would only waste money and time. `--winner-only` finishes just the top one.

Speed settings. Our fal account runs only **2 requests at a time**, so the harness keeps the number of fal calls low:
- Storyboards are written in 3 calls, one per ad mode (`NOSLOP_WRITER_BATCHES`), not many small ones.
- The judge waits in fal's queue rather than failing at the limit.
- The judge's coaching call is off (`--coach` turns it on). Revision still uses the judge's per-score reasons, failures and fix.
- Revision is one round with no re-judge.

Earlier settings, still in place:
- The product scrape and the brief read run at the same time.
- Storyboards are written in 10 parallel batches of 2.
- Rendering: shot 1 renders first, then the remaining shots render **in parallel** from its last frame. Shot 2 can still continue seamlessly from shot 1, but later "continue" shots become cuts. `--chain-shots` restores the slower sequential chain.
- The judge's median recalibration is off. It shifts every score toward 70 but rarely changes the ranking, and it costs about 2 minutes. `--recalibrate` turns it back on.

Storyboard batches still running after `--batch-timeout` seconds (default 180) are dropped, but the run always waits for at least half the batches (minimum 3). `--sequential` runs several briefs one after another.

To re-render prompts from an earlier run without paying for new prompts:

```bash
uv run noslop briefs/01-ep-133.md --from-run outputs/01-ep-133/runs/<id> --prompts p01,p04 -m minimax-h3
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

- **Default** (`-m minimax-h3 -q draft -k 3 --shots 3`): 3 ads × 15 s × $0.06/s ≈ **$2.70 per brief**, plus about $1-2 of LLM. On Kling 720p it's about $7.
- **`--budget 15`**: the run is aborted before rendering if the estimate is higher. Raise the flag deliberately.
- **`outputs/spend.jsonl`**: logs every run. The total so far is printed each time.
- **`--skip-video`**: LLM only, about $1. Use it while iterating on prompts and rubrics.

Suggested split: about $30 for development renders (use `-k 3`), and keep **$60 or more in reserve for the hidden briefs**.

## Product reference photo (step 0)

The harness fetches the `URL:` in the brief and collects candidate images from the page's meta tags, JSON-LD, `<img>` tags and any image links inside its scripts. JavaScript-built sites like nike.com only have them there: that change took nike.com from 1 candidate image to 45. It drops tiny and banner-shaped images and collapses duplicates. A vision LLM (`openrouter/router/vision`) then picks the cleanest product shot and describes it. That description goes into prompt generation, and the photo is uploaded to fal storage.

The vision model also picks a clean **logo** image when there is one, such as the Swoosh on black. It is passed as an extra reference so the model draws the real mark instead of inventing one. If an endpoint rejects the extra image, the retry drops it.

Renders then use each model's **reference-to-video** endpoint, at the same price as text-to-video. The photo guides what the product looks like but is *not* forced as the first frame, so every creative angle still works.

- The choice is cached in `outputs/<brief>/product/`. Use `--refresh-product` to re-scrape.
- If there's no URL, the page is blocked, or the vision model finds no suitable product (e.g. an app), the run falls back to plain text-to-video.
- `--product-image path.jpg` uses your own photo. `--no-product-ref` turns the step off.

## Finishing: voice-over, music bed and end card (step 6)

After the winner is picked, a vision LLM looks at its **last frame** together with the brief and the concept. It decides:
- a voice-over line of up to 12 words, using the storyboard's planned line (`mode_plan.voiceover_line`, or a comedy setup) if it has one
- an ElevenLabs v3 delivery tag, never whispered, and a voice
- the brand name
- a 3–6 word tagline that names something the viewer actually *saw*

These run at the same time:
- ElevenLabs v3 (`fal-ai/elevenlabs/tts/eleven-v3`) voices the line.
- **Music** (`src/noslop/music.py`):
  - **Direction:** a model call acting as the ad's music supervisor picks the track a top agency would license for this brand: genre, tempo, key, instruments and a style for each section. It bans cheesy, comedic music that imitates the action, and stock-corporate music. The tempo is chosen so the cuts land on downbeats. For the Nike storm ad it chose "cinematic drill / hybrid hip-hop with brass stabs, 143 BPM": held back while he's stuck, a drop to silence on the turn, full double-time on the payoff, and a brass hit on the card.
  - **Render:** ElevenLabs Music (`--music elevenlabs`, the default, about $0.60) gets a **section plan matched to the edit**: one section per shot plus an end-card outro, each lasting exactly as long as its shot. It falls back to a plain prompt, then to Lyria 2. `--music lyria` (about $0.10) and `--music cassette` (about $0.02) are cheaper.
  - **Sung jingle (`--vocals auto|on|off`):** the music direction step can turn the track into a sung brand jingle with an *original* hook lyric built on the end-card tagline. The hook is sung over the payoff and again over the end card, ending on the brand name, and the spoken voice-over is dropped. `auto` lets it choose: yes for brand and emotional ads, never for comedy that depends on a spoken line. If only an instrumental fallback renders, the voice-over is made after all. Nike example: gospel-soul hip-hop with brass, hook "Against the wind, then with it".
  - **Your own track:** `--music-file track.mp3` uses a royalty-free or licensed track instead, starting where the music starts.
  - `--music none` turns music off. If music fails, the ad is finished without it.

ffmpeg then mixes and edits:
- **Mix:** the music sits up front with the native sound effects (music at −17 LUFS before the mix), and both duck under the voice-over. Everything is loudness-normalised to −14 LUFS and fades out over the card.
- **End card:** the last frame is frozen, blurred and darkened, and held for 1.8 s. The tagline is shown large in bold condensed type in the centre, with the **brand logo** under it. It tries the logo the vision model picked first (`outputs/<brief>/product/logo.*`), then the site's own app icon (`icon.png`, the largest PNG from the web manifest, `apple-touch-icon` or favicons). The logo's plain background is removed, it's cropped, and it's drawn white if it's a one-colour mark. An app icon always gets the brand name in spaced capitals under it; a wide wordmark like the Swoosh stands alone. Long names shrink to fit. With no usable logo, the brand name appears on its own. Line breaks are balanced, and the type is drawn with Pillow (set `NOSLOP_FONT` to override).

Other details:
- Cost is about $0.70 per brief with ElevenLabs music (about $0.20 with `--music lyria`), logged in `spend.jsonl`.
- `outputs/<brief>/runs/<id>/final_raw.mp4` is the untouched clip, and is used if finishing fails.
- `--no-voiceover` and `--no-endcard` turn those parts off.
- To re-finish an already-rendered clip:
  `uv run noslop-finish briefs/02-nike.md outputs/02-nike/runs/<id>/final_raw.mp4 --run outputs/02-nike/runs/<id> --prompt p07`

## How prompts are written (from the prompting research)

- **Brief read (step 1b, cached in `outputs/<brief>/brief_read.json`)**: one LLM call works out what the product physically *does*, the facts we may use, a see-and-say moment, and the **10 obvious ideas the median AI ad would use**. Those ideas are banned in generation and shown to the judge.
- **Revise from the judge's feedback (step 3b, `--no-revise` to skip)**:
  - Chenxi's judge returns a reason behind every criterion score, strengths, failures and a fix. Its coaching pass also gives the top `k+2` scorers an improvement plan: what to keep, priority fixes with example rewrites, a beat plan, and model risks with workarounds.
  - The writer model revises each shortlisted storyboard from that feedback. It keeps the concept, mode and twist.
  - Originals and revisions are then judged **together in one call** (same scale, no recalibration), and the critic is applied to both. A revision replaces its original only if it scores higher.
  - Results go to `revisions.json` and `rejudge/`. The step adds about 3 minutes and $0.50, and it gives up after 210 s and keeps the originals.
- **Shortlist**: first the best storyboard from each mode, if it scores within 1.5 points of the overall best. Then by score, with at most `--max-per-lens` storyboards from one format. The top storyboard is always included.
- **Planned voice-over**: storyboards can plan their spoken line (`mode_plan.voiceover_line`, or the comedy setup and button). Finishing uses that line instead of writing a new one, so jokes that depend on a line keep it.
- **Ad modes (`taste_miner/out/ad_mode.md`, by akxro)**: batches rotate through *comedy*, *hero problem-solver* and *object only*, so every run explores all three. Each batch's format is drawn from the formats its mode suggests, if one is unused and buildable. Each storyboard fills in its mode's template (`mode_plan`, saved in `prompts.json`), and the judge sees a `Mode:` line with its key fields. The shared and per-mode checks go into the judge's per-run guidance file, restated where they assume music or on-screen text, which our pipeline doesn't do.
- **Shot spec, not prose**: the LLM fills structured fields:
  - framing and *one* camera move
  - subject (short when a product photo is attached)
  - one action *or* 2-3 timecoded beats
  - visible consequence
  - 3-5 context elements
  - light source and 3-5 named colours
  - labelled audio (`SFX:`, `Ambient:`, `No music.`)
  - final frame with negative space
  - at most one guard phrased positively
  - when the product is first visible
- **Rendering the prose**: `assemble_prompt` turns the spec into plain prose in the order the research recommends, and repeats the camera cue last. Clips default to 5 s.
- **Critic (`src/noslop/critic.py`, free)**: runs the research checklist on every spec before anything is rendered:
  - hype words
  - exactly one camera move
  - prompt length
  - audio stated, including whether there's music
  - no more than 2 words of model-rendered text
  - product visible by 2 s
  - a visible consequence
  - too many negatives

  Each broken rule subtracts 0.4 from the judge's score (2.0 at most), and the reasons are written to the trace.
- **Rubric**: [rubrics/prompt_rubric.md](rubrics/prompt_rubric.md) scores ABCD (attract, brand, connect) plus originality, renderability, specificity and payoff.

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
| Prompt judge (default) | `judge/` (Chenxi) via `noslop.judges:AdPromptJudge` | Weighted 0-100 rubric in [judge/rubric.md](judge/rubric.md): slop baseline, hard fails, near-duplicates. The adapter writes prompts as `.txt`, calls `run_judge` unchanged and maps the score to 0-10. Hard fails and brief fit < 3 are dropped. Uses Gemini if `GEMINI_API_KEY` is set, otherwise fal `any-llm`. Output goes to `runs/<id>/prompt_judge/`. If it errors, that batch falls back to the old judge. Standalone: `python -m judge --help`. |
| Old prompt judge | `--prompt-judge noslop.judges:RubricLLMPromptJudge` | Scores [rubrics/prompt_rubric.md](rubrics/prompt_rubric.md) bullets 1-10 with Claude and averages them. |
| Any other judge | `--prompt-judge mymod:MyJudge` | `async judge(brief, candidates, tracer) -> list[PromptScore]`. See `src/noslop/judges.py`. |
| Video judge | `--video-judge mymod:MyJudge` | `async judge(brief, videos, candidates, prompt_scores, tracer) -> list[VideoScore]`. `videos[i].local_path` is the mp4. The default only passes the prompt score through. |
| Scraper | `insights/_global.md`, `insights/<brief-slug>.md` | Markdown notes injected into prompt generation. See `insights/README.md`. |

Inside a judge, wrap model calls in `with tracer.step("name", model=..., prompt=...) as st:` and call `st.tool_call(...)` so they show up in `traces.json`.
