# Tesseract web app

A local web UI around the `noslop` pipeline: drop in a brief or product photo, watch the tesseract work, get the final ad, then give follow-up directions.

## Run

From the repo root:

```bash
python3 web/server.py
```

It opens http://localhost:8765. It uses the same `.env` / `FAL_KEY` as `uv run noslop`, and runs that command for you. Standard library only, so there's nothing to install.

**Demo mode (no spend):** fakes a run with the real stages and plays the newest `outputs/*/final.mp4`. Good for testing the UI or presenting without waiting 13 minutes:

```bash
TESSERACT_DEMO=1 python3 web/server.py
```

## What it does

- **Brief in:** type a brand, website and brief, click a sample brief, or drag a `.md` brief file (it reads `# Title` and `URL:`). Drop a product photo to use it as the reference image (`--product-image`).
- **Render settings:** model, quality, shots, ads to render, budget cap, and storyboards-only (~$1). The cost estimate uses the rates in `HARNESS.md`.
- **While generating:** the tesseract spins up and its 8 cubes split apart and lock back together. Each pipeline stage is ticked off live, with the full log available.
- **Final cut:** the video bursts out of the tesseract. You get a download, `traces.json`, and the voice-over line.
- **Follow-ups:** type or click a direction ("Make it funnier", "Show the product in the first second"). It re-runs the pipeline with the previous winning concept and your direction added to the brief. Each version is kept, so you can switch between v1, v2 and so on.
- **Library:** every `outputs/*/final.mp4`, click to play.
- **The tesseract itself:** drag to rotate, scroll to rotate through the 4th dimension, double-click to split it into its 8 cubes.

## Files

- `server.py`: HTTP server, job runner, live progress (server-sent events), video streaming
- `index.html`: the whole front end, including the 4D tesseract renderer
- `logo.svg` (icon) and `logo-wordmark.svg` (icon + TESSERACT): generated from the same 4D projection
- `briefs/`, `uploads/`: created at runtime for web-submitted briefs and photos (git-ignored)

Env vars: `TESSERACT_PORT` (default 8765), `TESSERACT_CMD` (default `uv run noslop`), `TESSERACT_DEMO=1`, `TESSERACT_NO_BROWSER=1`.
