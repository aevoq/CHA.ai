# taste_miner

Finds short videos that **over-performed compared with similar posts**, breaks down how each one works,
and contrasts the hits with the weaker posts to write prompt files for the video harness.

```
collect    YouTube Data API + Reddit API + your own URL list -> scored posts
analyse    Claude breaks each hit/baseline into hook, format, pacing, style, audio, "steal this"
synthesise Claude contrasts hits vs baselines (plus a lift table) -> prompt files
```

## Setup
```bash
pip install -r requirements.txt
cp .env.example .env    # fill in keys
```
- **Claude:** put your fal key in `FAL_KEY` (Claude runs through fal's OpenRouter endpoint), or use `ANTHROPIC_API_KEY`.
- **YouTube key:** Google Cloud console -> enable "YouTube Data API v3" -> create an API key.
- **Reddit:** https://www.reddit.com/prefs/apps -> create a "script" app -> client id + secret.
- Either source is optional; whatever isn't configured is skipped.

## Run
Everything lives in this one folder. Open a terminal here (`cd taste_miner`), then:
```bash
python run.py all              # thumbnails as images (default)
python run.py all --no-images  # cheapest
python run.py all --frames     # best: real frames incl. the first 3s (needs yt-dlp + ffmpeg)
```
Steps can be run one at a time (`collect`, `analyse`, `synthesise`). Analysis is cached, so you can
re-run without paying again for posts already analysed.

## Outputs (`out/`)
| file | plug into |
|---|---|
| `craft_guide.md` | system prompt for ideation / scripting |
| `format_library.json` | the References / Directions stage (sample formats from it) |
| `critic_rubric.md` | the pairwise judge |
| `guide.json`, `lift_table.json` | the raw data behind it, for the demo trace |

## How "good" is decided
Within each search query or subreddit, every post gets a z-scored mix of reach per day,
reach relative to followers, and engagement (likes + comments relative to views). The top 30% are hits
and the bottom 30% are baselines. URLs in `urls.txt` always count as hits. The synthesis step only keeps
patterns that appear **more often in hits than in baselines**, so it doesn't list things every video does.

## Notes
- TikTok and Instagram have no open API for this. Add individual public posts to `urls.txt` instead.
- Viewer comments are pulled for every hit and baseline, because they're the most direct evidence of *why* people liked something.
- The guide is a menu of options, not a template. Feed the harness a random subset of formats each run
  so the outputs keep varying.

## Meme library (comedy mode)
`meme_miner.py` uses **Gemini with Google Search** to find meme formats that brands use in commercials,
then curates them into a brand-safe library for Mode 1 (Comedy) in `out/ad_mode.md`.
```bash
python meme_miner.py                                  # -> out/meme_library.json + out/meme_guide.md
python meme_miner.py --brief ../briefs/04-granola.md  # adds searches for that product's category
python meme_miner.py --dry-run                        # show the searches, no API calls
```
- Needs `GEMINI_API_KEY` (repo-root `.env` or `taste_miner/.env`). Model: `MEME_MODEL`, else `GEMINI_MODEL`, else `gemini-3.1-pro-preview`.
- Keeps the joke's **mechanic** only, never the meme's images, footage, sounds or the real people in it.
- Brand-safe: no insults, no punching down, no politics, religion, tragedy or sexual content, no real people or copyrighted characters. The prompts enforce this, then a keyword screen in code drops anything that slips through. What was left out, and why, is listed in `meme_guide.md`.
- Every format lists the web pages it came from (from Gemini's search grounding).
- The pipeline picks it up automatically: comedy batches get 3 random formats as optional inspiration
  (`NOSLOP_MEMES_PER_BATCH`, 0 = off). No library file means no change.
