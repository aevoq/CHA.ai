"""meme_miner: search the web with Gemini for brand-safe meme formats that work in commercials.

Feeds the COMEDY ad mode (out/ad_mode.md, Mode 1). Gemini runs with Google Search grounding, so
every format comes with the pages it was found on. What we keep is the *mechanic* of a meme (how
the joke is built and why people share it), never the meme's image, footage, sound or the people in it,
so the pipeline can rebuild the joke with original characters and the client's product.

    python meme_miner.py                         # general library -> out/meme_library.json + out/meme_guide.md
    python meme_miner.py --brief ../briefs/04-granola.md   # adds searches for that product category
    python meme_miner.py --dry-run               # print the searches it would run, no API calls

Safety: no insults, no punching down, no politics/religion/tragedy/sexual content, no real identifiable
people, no copyrighted characters, songs or footage. Enforced twice: in the prompts, and by a keyword
screen in code on the final list (anything it flags is dropped and logged in meme_raw.json).

Needs GEMINI_API_KEY (repo-root .env or taste_miner/.env). Model: MEME_MODEL, else GEMINI_MODEL,
else gemini-3.1-pro-preview.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

# The ad modes' comic engines (out/ad_mode.md, Mode 1). Each format is mapped to one of these.
COMIC_ENGINES = ["exaggeration", "incongruity", "escalation", "deadpan", "loophole"]

SEARCHES = [
    "brand commercials and ads in the last 12 months that used a popular meme format or internet trend, and how audiences reacted",
    "most shared funny brand ads on TikTok and Instagram Reels this year: what meme or trend format they used",
    "evergreen meme formats brands reuse in advertising (e.g. expectation vs reality, POV, starter pack, escalation) with examples",
    "award-winning humorous commercials (Cannes Lions, D&AD, Super Bowl) built on an internet meme structure",
    "deadpan and absurd product ad trends that went viral recently, with brand examples",
    "brands that tried meme marketing and it backfired or felt cringe: what went wrong",
]

SAFETY_RULES = """Brand-safety rules (hard rules: leave out anything that breaks one):
- No insults, mockery or put-downs of anyone; no punching down at a group (age, gender, race, religion,
  body, disability, nationality, class, sexuality, job).
- No politics, religion, war, tragedy, disasters, crime, health scares, drugs, alcohol abuse, sexual content or gore.
- No real identifiable people (celebrities, influencers, meme "stars", politicians), and no format whose joke
  depends on a specific real person's face, voice or name.
- No copyrighted characters, film/TV footage, licensed songs or sounds, or other brands' logos. Keep only the
  structure, which can be rebuilt with original characters and the advertiser's own product.
- No formats whose humour comes from cruelty, humiliation, pranks on unwilling people or dangerous stunts.
- Light-hearted and kind: the product causes or resolves the joke, and the viewer is laughing with it."""

PIPELINE_FIT = """Our video pipeline: ~15 s ads made of 3 AI-generated shots (~5 s each), a voice-over of one line
added in editing, and one end card. It can't put captions or text overlays in the shots and can't do lip-synced
dialogue, so a meme whose joke lives in on-screen text must be carried by pictures, sound effects or the
voice-over line instead. Say how in "video_build"."""

SEARCH_PROMPT = """You are a comedy researcher for an advertising team. Use Google Search to research:

"{query}"
{category_line}
Find meme and internet-humour FORMATS (reusable joke structures) that real brands have used, or could use, in
commercials. For each format, report how the joke is built, why people share it, and concrete brand ad
examples with where you found them.

{safety}

{pipeline}

Return ONLY a JSON object inside a ```json fenced block:
{{
  "formats": [
    {{
      "name": "short name of the format",
      "mechanic": "how the joke works, in one or two sentences",
      "structure_beats": ["beat 1 (setup)", "beat 2", "beat 3 (turn / punchline)"],
      "why_it_works": "why audiences share it",
      "comic_engine": "one of: {engines}",
      "brand_examples": [{{"brand": "...", "what_they_did": "...", "year": "..."}}],
      "fits_products_like": "kinds of products or benefits this suits",
      "freshness": "evergreen | current trend | fading",
      "cringe_risk": "what makes brand versions of this feel forced"
    }}
  ]
}}
Give 4-8 formats. Only include brand examples you actually found in search results."""

CURATE_PROMPT = """You are the brand-safety and comedy editor for an advertising team. Below are meme formats that
researchers found with web search (with their sources). Build the team's final meme library from them.

1. Merge duplicates (same joke structure under different names); keep the clearest name and all sources.
2. Apply the safety rules strictly. Drop any format that breaks one, and list it under "rejected" with the reason.
3. Drop formats that only work as a still image or only through on-screen text that can't be carried another way.
4. For each kept format, add how to build it in our pipeline, what to avoid, and a safe example for a
   neutral product.
{category_line}
{safety}

{pipeline}

Research (JSON):
{research}

Return ONLY a JSON object inside a ```json fenced block:
{{
  "formats": [
    {{
      "name": "...",
      "mechanic": "...",
      "structure_beats": ["...", "...", "..."],
      "why_it_works": "...",
      "comic_engine": "one of: {engines}",
      "fits_products_like": "...",
      "freshness": "evergreen | current trend | fading",
      "video_build": "how to make it as 3 shots + one voice-over line + end card, no in-shot text, no lip-sync",
      "example_for_a_neutral_product": "a 1-2 sentence safe example (an original idea, not a copy of an ad)",
      "avoid": "what would make it insulting, off-brand or cringe",
      "brand_examples": [{{"brand": "...", "what_they_did": "...", "year": "..."}}],
      "source_ids": [0, 3]
    }}
  ],
  "rejected": [{{"name": "...", "reason": "which safety rule or fit problem"}}]
}}
source_ids are the integer ids of the sources listed in the research. Keep 8-15 formats, ordered by how well
they suit light-hearted, brand-safe product comedy."""

# Second line of defence: a keyword screen on the curated output.
UNSAFE = re.compile(
    r"\b(insult\w*|slur\w*|mock(?:ing|s)? (?:the |a )?(?:fat|old|poor|ugly)|body[- ]?sham\w*|"
    r"humiliat\w*|bully\w*|racis\w*|sexis\w*|homophob\w*|politic\w*|election|religio\w*|war|terror\w*|"
    r"tragedy|shooting|suicide|cocaine|drunk|nsfw|sexual|porn\w*|gore|prank\w* on)\b", re.I)
# (deliberately not screened: "roast" and "drug" - coffee roasts and drugstores are fine; the prompts handle intent)
SAFETY_FIELDS = ("name", "mechanic", "structure_beats", "why_it_works", "video_build",
                 "example_for_a_neutral_product", "fits_products_like")


def load_env() -> None:
    for p in (HERE / ".env", HERE.parent / ".env"):
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.removeprefix("export ").partition("=")
                v = v.strip().strip('"').strip("'")
                if k.strip() and v and k.strip() not in os.environ:
                    os.environ[k.strip()] = v


def model_name() -> str:
    return os.environ.get("MEME_MODEL") or os.environ.get("GEMINI_MODEL") or "gemini-3.1-pro-preview"


def gemini(prompt: str, search: bool, temperature: float = 0.4, retries: int = 3) -> tuple[str, list[dict]]:
    """One Gemini call. With search=True, Google Search grounding is on. Returns (text, sources)."""
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise SystemExit("Set GEMINI_API_KEY in the repo-root .env (or taste_miner/.env)")
    body: dict = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                  "generationConfig": {"temperature": temperature}}
    if search:
        body["tools"] = [{"google_search": {}}]
    req_body = json.dumps(body).encode("utf-8")
    url = API.format(model=model_name())
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=req_body, method="POST",
                                     headers={"Content-Type": "application/json", "x-goog-api-key": key})
        try:
            with urllib.request.urlopen(req, timeout=int(os.environ.get("MEME_TIMEOUT", "300"))) as r:
                resp = json.loads(r.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:1000]
            if e.code not in (429, 500, 502, 503, 504) or attempt == retries:
                raise RuntimeError(f"Gemini HTTP {e.code}: {detail}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == retries:
                raise RuntimeError(f"Gemini network error: {e}") from None
        time.sleep(2 ** attempt * 3)
    cand = (resp.get("candidates") or [{}])[0]
    text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []) if not p.get("thought"))
    sources = []
    for ch in (cand.get("groundingMetadata") or {}).get("groundingChunks", []) or []:
        web = ch.get("web") or {}
        if web.get("uri"):
            sources.append({"title": web.get("title", ""), "url": web["uri"]})
    return text, sources


def extract_json(text: str) -> dict:
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    t = (m.group(1) if m else text).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        a, b = t.find("{"), t.rfind("}")
        if a != -1 and b > a:
            return json.loads(t[a:b + 1])
        raise


def brief_category(brief_path: str | None) -> tuple[str, list[str]]:
    """Optional brief: adds two searches about that product's category."""
    if not brief_path:
        return "", []
    text = Path(brief_path).read_text(encoding="utf-8")
    name = next((ln.lstrip("# ").strip() for ln in text.splitlines() if ln.startswith("#")), Path(brief_path).stem)
    body = " ".join(ln.strip() for ln in text.splitlines() if ln.strip() and not ln.startswith(("#", "URL:")))[:400]
    line = f"\nThe advertiser this time: {name}. {body}\nPrefer formats that suit this kind of product.\n"
    extra = [f"funny meme-style ads for products like this: {body[:200]} (examples from competitors or the category)",
             f"internet humour and in-jokes in the community around this kind of product: {body[:200]}"]
    return line, extra


def screen(fmt: dict) -> str | None:
    """Return the matched unsafe term, or None if the format passes the keyword screen."""
    blob = " ".join(json.dumps(fmt.get(f, ""), ensure_ascii=False) for f in SAFETY_FIELDS)
    m = UNSAFE.search(blob)
    return m.group(0) if m else None


def write_guide(path: Path, lib: dict) -> None:
    how = (f"curated by `{lib['model']}` from the research in `{Path(lib['research_file']).name}`"
           if lib.get("research_file") else f"with `{lib['model']}` and Google Search")
    L = ["# Meme library for comedy ads", "",
         f"Generated {lib['generated_at']}, {how}. Feeds Mode 1 (Comedy) in `ad_mode.md`.", "",
         "**Use the mechanic, never the meme itself:** no original images, footage, sounds or real people. "
         "Rebuild the joke with original characters, and make the product cause or resolve it.", ""]
    for i, f in enumerate(lib["formats"], 1):
        L += [f"## {i}. {f.get('name', '')}", "",
              f"- **Engine:** {f.get('comic_engine', '')} · **Freshness:** {f.get('freshness', '')}",
              f"- **Mechanic:** {f.get('mechanic', '')}",
              "- **Beats:** " + " → ".join(f.get("structure_beats") or []),
              f"- **Why it works:** {f.get('why_it_works', '')}",
              f"- **Fits:** {f.get('fits_products_like', '')}",
              f"- **Build it in our pipeline:** {f.get('video_build', '')}",
              f"- **Safe example:** {f.get('example_for_a_neutral_product', '')}",
              f"- **Avoid:** {f.get('avoid', '')}"]
        ex = f.get("brand_examples") or []
        if ex:
            L.append("- **Seen in:** " + "; ".join(
                f"{e.get('brand', '')} ({e.get('year', '')}): {e.get('what_they_did', '')}" for e in ex if isinstance(e, dict)))
        if f.get("sources"):
            L.append("- **Sources:** " + ", ".join(f"[{s.get('title') or 'link'}]({s['url']})" for s in f["sources"]))
        L.append("")
    if lib.get("rejected"):
        L += ["## Left out", ""] + [f"- {r.get('name', '')}: {r.get('reason', '')}" for r in lib["rejected"]] + [""]
    path.write_text("\n".join(L), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Search the web with Gemini for brand-safe meme formats for comedy ads.")
    ap.add_argument("--brief", help="Optional brief .md: adds searches for that product category")
    ap.add_argument("--out", default=str(OUT), help="Output folder (default: taste_miner/out)")
    ap.add_argument("--workers", type=int, default=3, help="Parallel searches (default 3)")
    ap.add_argument("--dry-run", action="store_true", help="Print the searches and exit")
    ap.add_argument("--research", help="Skip Gemini's search step and curate this research file instead: JSON "
                    '{"sources": [{"title", "url"}], "formats": [{..., "source_ids_from_search": [ids]}]}. '
                    "For when search grounding has no quota, or research came from elsewhere.")
    args = ap.parse_args(argv)

    load_env()
    category_line, extra = brief_category(args.brief)
    queries = SEARCHES + extra
    if args.dry_run:
        print(f"model: {model_name()}")
        print("\n".join(f"- {q}" for q in queries))
        return 0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    trace: dict = {"model": model_name(), "started_at": started.isoformat(), "searches": [], "curate": None}

    # 1) Grounded searches, in parallel.
    def run(q: str) -> dict:
        prompt = SEARCH_PROMPT.format(query=q, category_line=category_line, safety=SAFETY_RULES,
                                      pipeline=PIPELINE_FIT, engines=" | ".join(COMIC_ENGINES))
        t0 = time.time()
        try:
            text, sources = gemini(prompt, search=True)
            formats = extract_json(text).get("formats", [])
            err = None
        except Exception as e:  # noqa: BLE001 - one failed search shouldn't kill the run
            text, sources, formats, err = "", [], [], f"{type(e).__name__}: {e}"
        print(f"  search: {len(formats)} formats, {len(sources)} sources{' (' + err + ')' if err else ''} <- {q[:70]}")
        return {"query": q, "formats": formats, "sources": sources, "raw": text, "error": err,
                "duration_ms": int((time.time() - t0) * 1000)}

    if args.research:
        given = json.loads(Path(args.research).read_text(encoding="utf-8"))
        print(f"Using research from {args.research} (search step skipped)")
        found = [{"query": f"research file: {args.research}", "formats": given.get("formats", []),
                  "sources": [{"title": s.get("title", ""), "url": s["url"]} for s in given.get("sources", [])],
                  "raw": "", "error": None, "duration_ms": 0, "ids_given": True}]
        trace["research_file"] = args.research
    else:
        print(f"Searching with {model_name()} ({len(queries)} searches)...")
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            found = list(ex.map(run, queries))
    trace["searches"] = found

    # Number every source once, so the curator can cite them by id.
    sources: list[dict] = []
    seen: dict[str, int] = {}
    research = []
    for f in (x for x in found if x.get("ids_given")):  # research file: keep its own numbering
        for s in f["sources"]:
            seen.setdefault(s["url"], len(sources))
            sources.append(s)
        research += [fmt for fmt in f["formats"] if isinstance(fmt, dict)]
    for f in (x for x in found if not x.get("ids_given")):
        ids = []
        for s in f["sources"]:
            if s["url"] not in seen:
                seen[s["url"]] = len(sources)
                sources.append(s)
            ids.append(seen[s["url"]])
        for fmt in f["formats"]:
            if isinstance(fmt, dict):
                research.append({**fmt, "source_ids_from_search": ids})
    if not research:
        (out / "meme_raw.json").write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
        print("No formats found; see out/meme_raw.json", file=sys.stderr)
        return 1

    # 2) Curate: merge, safety-filter, adapt to the pipeline (no search needed).
    print(f"Curating {len(research)} candidate formats from {len(sources)} sources...")
    payload = {"sources": [{"id": i, **s} for i, s in enumerate(sources)], "formats": research}
    prompt = CURATE_PROMPT.format(category_line=category_line, safety=SAFETY_RULES, pipeline=PIPELINE_FIT,
                                  research=json.dumps(payload, ensure_ascii=False), engines=" | ".join(COMIC_ENGINES))
    text, _ = gemini(prompt, search=False, temperature=0.2)
    trace["curate"] = {"raw": text}
    curated = extract_json(text)

    # 3) Keyword screen + attach real source URLs (only ids that exist; Gemini can't invent links here).
    kept, rejected = [], list(curated.get("rejected") or [])
    for fmt in curated.get("formats") or []:
        if not isinstance(fmt, dict) or not fmt.get("name"):
            continue
        hit = screen(fmt)
        if hit:
            rejected.append({"name": fmt["name"], "reason": f"keyword screen: '{hit}'"})
            continue
        if fmt.get("comic_engine") not in COMIC_ENGINES:
            fmt["comic_engine"] = "incongruity"
        ids = [i for i in (fmt.pop("source_ids", None) or []) if isinstance(i, int) and 0 <= i < len(sources)]
        fmt["sources"] = [sources[i] for i in dict.fromkeys(ids)]
        kept.append(fmt)

    lib = {"generated_at": started.strftime("%Y-%m-%d"), "model": model_name(),
           "brief": args.brief, "research_file": args.research, "safety_rules": SAFETY_RULES, "formats": kept, "rejected": rejected}
    (out / "meme_library.json").write_text(json.dumps(lib, indent=2, ensure_ascii=False), encoding="utf-8")
    write_guide(out / "meme_guide.md", lib)
    trace["finished_at"] = datetime.now(timezone.utc).isoformat()
    (out / "meme_raw.json").write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Kept {len(kept)} formats, left out {len(rejected)}.")
    print(f"-> {out / 'meme_library.json'}\n-> {out / 'meme_guide.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
