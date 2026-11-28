# Submission

Fill this in before the submission deadline and submit your fork link through the hackathon portal.

## Team

- **Team name: Tesseract**:
- **Members: Abdullah, Chenxi and Nathan**:
- **Hidden brief(s) run**:

## How it works

Our system turns a brief into a finished ad in four stages, and every stage writes to `traces.json`.

1. **Taste research (done once, offline).** `taste_miner/` collected ~90 short promo videos from YouTube, scored each one against similar videos (reach, reach relative to channel size, engagement), and had Claude break down the hits and the under-performers. Comparing the two produced a craft guide (`taste_miner/out/craft_guide.md`): principles, opening hooks, things to avoid, and a library of 12 video formats (`format_library.json`), all limited to what our AI pipeline can actually make.
2. **Ideation.** TODO — e.g. the model reads the brief, lists the obvious ideas and bans them, samples formats from the library, and pitches several distinct directions using the craft guide.
3. **Generation.** TODO — e.g. which fal models make the images, video, voice and music, and how the clips are assembled into the final video.
4. **Judging.** TODO — e.g. a judge model compares candidates pairwise using `critic_rubric.md` (surprise, clarity, fit to brief, distinctiveness) and keeps a revision only if it beats the original.

## How to run


Setup and command to pass in a brief and produce a final video plus `traces.json`.

```bash
# Example:
# <your command> briefs/01-ep-133.md
```

Required environment variables (names only, no keys):
- `FAL_KEY`

## Outputs

Include the final video (repo path or public link) and `traces.json` path for each hidden brief:

| Brief | Final video | Trace |
|---|---|---|
| Hidden brief 1 | | |
| Hidden brief 2 | | |

## Notes for judges

Anything worth flagging about what worked, what broke or what you would build next.
