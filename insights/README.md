# insights/ (where the scraper writes)

The harness reads these files and injects them into the prompt generator as research notes:

- `_global.md`: what makes great short-form video in general (hooks, pacing, formats that work). Used for every brief.
- `<brief-slug>.md`, e.g. `01-ep-133.md`: notes specific to one brief (competitor ads, the brand's best-performing videos, category conventions).
- Any extra file can also be passed with `--insights path/to/file.md`.

Plain markdown is fine. Keep it dense, around 1-3k words. For each example, describe *why* it works (hook, structure, camera, sound), not just that it exists. The generator is told to use these as inspiration, not to copy them.
