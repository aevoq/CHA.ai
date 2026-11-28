# Submission

Fill this in before the submission deadline and submit your fork link through the hackathon portal.

## Team

- **Team name**: Tesseract
- **Members**: Abdullah, Chenxi and Nathan
- **Hidden brief(s) run**:

## How it works

Our system turns a brief into a finished ad in four stages, and every stage writes to `traces.json`.

1. **Taste research (done once, offline).** `taste_miner/` collected ~90 short promo videos from YouTube, scored each one against similar videos (reach, reach relative to channel size, engagement), and had Claude break down the hits and the under-performers. Comparing the two produced a craft guide (`taste_miner/out/craft_guide.md`): principles, opening hooks, things to avoid, and a library of 12 video formats (`format_library.json`), all limited to what our AI pipeline can actually make.
2. **Ideation.** The harness first scrapes the brief's URL for a product photo, and a vision model picks the cleanest shot. Claude (Opus 5.5 via fal) then reads the brief once. It decides whether the brief is for a product or a brand, and works out what the product visibly does and which brand codes make the ad recognisable without text. It also lists the 10 ideas the median AI ad would use, and those are banned. It then writes 20 storyboards in parallel batches. Each batch is given:
   - an **ad mode** (`taste_miner/out/ad_mode.md`). The modes are comedy, hero problem-solver and object only, and they rotate so every run explores all three. Each storyboard fills in its mode's template, such as comic technique, turn and product role, before any shot is written.
   - a **format** from the library that suits that mode
   - the craft guide
   - concepts from earlier runs, which it must not reuse

   Each storyboard is 3 shots of about 5 s (hook, proof, payoff). Each shot is a structured spec, not free prose: framing, one camera move, subject, action or timed beats, consequence, setting, light, palette, labelled sound and the final frame. The spec is then assembled into the prompt in the order the video-prompting research recommends.
3. **Generation.** The winning storyboard is rendered on a fal video model. We use Kling v4 at 720p for final ads. The CLI default is the cheaper MiniMax H3, and Wan, Seedance and Veo are also supported. Shots are rendered in order:
   - Shot 1 uses the product photo as a reference.
   - Each later shot is also conditioned on the previous shot's last frame. That keeps the same person, setting and light across cuts, or continues the motion directly.

   ffmpeg stitches the shots into an ad of about 15 s. A vision model then looks at the last frame and plans the finish: an original tagline and a voice-over line of up to 12 words. ElevenLabs v3 on fal voices the line. The native audio is ducked under the voice-over and the mix is loudness-normalised. A brand and tagline end card, drawn with Pillow, fades in at the end, placed in the calmest part of the frame. A cost estimate is checked against `--budget` before anything is rendered.
4. **Judging.** Every storyboard is scored before anything is rendered, so money is only spent on the best ideas.
   - **Chenxi's prompt judge** (`judge/`, Gemini 2.5 Pro via fal) scores it out of 100 against a weighted rubric: originality, surprise, brief fit, ad strength, directability and feasibility.
   - It applies a slop baseline and detects near-duplicates.
   - It applies hard fails. Any hard fail, or a brief fit below 3, removes the storyboard.
   - The harness writes the judge a guidance file for each run. It holds the brief's recognition test (a viewer must know whose ad it is before the end card), the brand codes, the brief's banned obvious ideas, the research checks from `critic_rubric.md`, and the shared and per-mode checks from `ad_mode.md`.
   - A free rule-based critic then subtracts points for breaking the prompting research: hype words, more than one camera move, over-long prompts, the product not visible within 2 s, music inside shots, and so on.
   - The top storyboards are shortlisted. The shortlist takes the best storyboard of each ad mode first, then fills by score with a cap per format.
   - **Revision loop:** the judge's per-criterion reasons and coaching plans (what to keep, priority fixes with example rewrites, model risks) go back to the writer model, which revises each shortlisted storyboard. Originals and revisions are re-judged side by side in one call, and a revision is kept only if it beats its original.

## How to run

Setup and command to pass in a brief and produce a final video plus `traces.json`:

```bash
uv sync
cp .env.example .env                                   # add FAL_KEY
uv run noslop briefs/<brief>.md -k 1 -m kling-v4 --budget 4
# -> outputs/<brief>/final.mp4 and outputs/<brief>/traces.json
```

Several briefs can go in one command; they run in parallel (about 13 minutes in total). Without `-k 1 -m kling-v4`, the defaults render the top 3 storyboards on MiniMax (cheaper). `--skip-video` stops after ideation and judging. See [HARNESS.md](HARNESS.md) for every option.

Required environment variables (names only, no keys):
- `FAL_KEY` (every model call: Claude, Gemini, video and voice all go through fal)
- `JUDGE_PROVIDER=fal`. Optional; `gemini` together with `GEMINI_API_KEY` calls Google directly.

## Outputs

Include the final video (repo path or public link) and `traces.json` path for each hidden brief:

| Brief | Final video | Trace |
|---|---|---|
| Hidden brief 1 | | |
| Hidden brief 2 | | |

## Notes for judges

Anything worth flagging about what worked, what broke or what you would build next.
