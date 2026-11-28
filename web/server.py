"""Tesseract web app: a local UI around the `noslop` pipeline.

    python3 web/server.py            # real runs (needs FAL_KEY in .env, uv installed)
    TESSERACT_DEMO=1 python3 web/server.py   # fake runs, no spend - for UI testing / demos

Then open http://localhost:8765. Standard library only, no installs.
"""
from __future__ import annotations

import base64
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

WEB = Path(__file__).resolve().parent
REPO = WEB.parent
OUTPUTS = REPO / "outputs"
BRIEFS_DIR = WEB / "briefs"
UPLOADS = WEB / "uploads"
PORT = int(os.environ.get("TESSERACT_PORT", "8765"))
CMD = shlex.split(os.environ.get("TESSERACT_CMD", "uv run noslop"))
DEMO = os.environ.get("TESSERACT_DEMO") == "1"

# pipeline log line -> (stage index, label). Stages match the order noslop prints them in.
STAGES = ["Product reference", "Reading the brief", "Writing storyboards", "Judging",
          "Rendering", "Picking the winner", "Finishing", "Done"]
STAGE_RULES = [
    (re.compile(r"^0\. product reference"), 0),
    (re.compile(r"^1b?\. "), 1),
    (re.compile(r"^1-3\. reusing"), 2),
    (re.compile(r"^2\. generated"), 2),
    (re.compile(r"^3\. judged"), 3),
    (re.compile(r"^4\. render plan"), 4),
    (re.compile(r"^\[\d+/\d+\]"), 4),
    (re.compile(r"^5\. winner"), 5),
    (re.compile(r"^6\. finish"), 6),
    (re.compile(r"^final ->"), 7),
    (re.compile(r"^--skip-video"), 7),
]
TAG = re.compile(r"^\[[\w\-]+\]\s?")

JOBS: dict[str, dict] = {}
LOCK = threading.Lock()

STAGE_THOUGHTS = [
    "Scanning the website for the hero product and brand marks",
    "Reading the brief: what does this thing physically do?",
    "Writing storyboards across comedy, hero and object-only modes",
    "Judging every storyboard against the rubric",
    "Rendering the winner (Kling multi-shot: one generation with real cuts)",
    "Comparing renders, picking the winner",
    "Finishing: music (or a sung jingle), voice-over and the logo end card",
    "Final cut locked",
]


def think(job: dict, kind: str, text: str) -> None:
    text = " ".join(str(text).split())
    if not text:
        return
    with LOCK:
        job["thoughts"].append({"t": round(time.time() - job["started"], 1), "kind": kind, "text": text[:260]})


def _load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def watcher(job: dict) -> None:
    """Polls the pipeline's output files and turns each new one into thoughts + HUD stats."""
    brief_dir = OUTPUTS / job["slug"]
    seen: set[str] = set()
    while True:
        done = job["status"] != "running"
        run_dir = Path(job["run_dir"]) if job.get("run_dir") else None
        # product reference
        if "product" not in seen:
            for pj in brief_dir.glob("**/product.json"):
                ref = _load(pj)
                if ref:
                    seen.add("product")
                    think(job, "scan", f"Product locked: {ref.get('description', '')}")
                    lp = Path(ref.get("local_path") or "")
                    lp = lp if lp.is_absolute() else REPO / lp
                    if lp.is_file() and OUTPUTS.resolve() in lp.resolve().parents:
                        with LOCK:
                            job["product_img"] = str(lp.resolve().relative_to(REPO.resolve()))
                break
        # brief read
        if "brief" not in seen and (br := _load(brief_dir / "brief_read.json")):
            seen.add("brief")
            if br.get("brief_type"): think(job, "fact", f"Brief type: {br['brief_type']}")
            if br.get("product_function"): think(job, "fact", f"What it does on camera: {br['product_function']}")
            if br.get("audience"): think(job, "fact", f"Audience: {br['audience']}")
            if br.get("brand_promise"): think(job, "fact", f"Brand promise: {br['brand_promise']}")
            for f in (br.get("key_facts") or [])[:4]: think(job, "fact", f)
            if br.get("see_and_say"): think(job, "idea", f"See-and-say moment: {br['see_and_say']}")
            obvious = br.get("obvious_ideas") or []
            for o in obvious: think(job, "reject", o)
            with LOCK:
                job["stats"]["banned"] = len(obvious)
        if run_dir:
            if "prompts" not in seen and isinstance(cands := _load(run_dir / "prompts.json"), list):
                seen.add("prompts")
                for c in cands:
                    tag = f"[{c.get('mode') or c.get('lens', '')}] " if (c.get("mode") or c.get("lens")) else ""
                    think(job, "idea", f"{c.get('id', '')} {tag}{c.get('concept', '')}")
                    if c.get("twist"): think(job, "twist", f"{c.get('id', '')} twist: {c['twist']}")
                with LOCK:
                    job["stats"]["storyboards"] = len(cands)
            if "scores" not in seen and isinstance(sc := _load(run_dir / "prompt_scores.json"), list):
                seen.add("scores")
                sc = sorted(sc, key=lambda x: -float(x.get("score", 0)))
                for x in sc[:6]:
                    fb = x.get("feedback") or {}
                    why = fb.get("strengths") or fb.get("score_reasons") or x.get("notes") or ""
                    if isinstance(why, list): why = why[0] if why else ""
                    if isinstance(why, dict): why = next(iter(why.values()), "")
                    think(job, "judge", f"{x.get('prompt_id')} scored {float(x.get('score', 0)):.1f}" + (f": {why}" if why else ""))
                for x in sc[max(6, len(sc) - 2):]:   # the two weakest, only if not already shown as top
                    fb = x.get("feedback") or {}
                    why = fb.get("failures") or x.get("notes") or ""
                    if isinstance(why, list): why = why[0] if why else ""
                    think(job, "reject", f"{x.get('prompt_id')} {float(x.get('score', 0)):.1f}" + (f": {why}" if why else ""))
                with LOCK:
                    job["stats"]["best"] = round(float(sc[0].get("score", 0)), 2) if sc else None
            if "short" not in seen and isinstance(top := _load(run_dir / "shortlist.json"), list):
                seen.add("short")
                ids = [t.get("id", "?") if isinstance(t, dict) else str(t) for t in top]
                think(job, "stage", "Shortlist: " + ", ".join(ids))
        if done:
            return
        time.sleep(0.7)


# --------------------------------------------------------------------------- jobs

def slugify(s: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
    return (s or "brief")[:40]


def build_brief(title: str, url: str, text: str, followups: list[str], previous: str | None) -> str:
    md = f"# {title.strip() or 'Untitled'}\n\n"
    if url.strip():
        md += f"URL: {url.strip()}\n\n"
    md += (text.strip() or f"Make an ad for {title}.") + "\n"
    if followups:
        md += "\n## Creative direction from the client (follow-up)\n\n"
        if previous:
            md += f"The previous version was: {previous}\nKeep what worked; change what is asked below.\n\n"
        md += "".join(f"- {f.strip()}\n" for f in followups if f.strip())
    return md


def winner_concept(job: dict) -> str | None:
    """Best effort: the concept of the winning storyboard of a finished job, for follow-up context."""
    run_dir, win = job.get("run_dir"), job.get("winner")
    if not run_dir or not win:
        return None
    try:
        for c in json.loads((Path(run_dir) / "prompts.json").read_text()):
            if c.get("id") == win:
                return c.get("concept")
    except Exception:
        pass
    return None


def new_job(payload: dict) -> dict:
    jid = uuid.uuid4().hex[:8]
    parent = JOBS.get(payload.get("parent") or "")
    followups = list(payload.get("followups") or [])
    title = payload.get("title") or (parent and parent["title"]) or "Untitled"
    url = payload.get("url") if payload.get("url") is not None else (parent or {}).get("url", "")
    text = payload.get("brief") if payload.get("brief") is not None else (parent or {}).get("brief", "")
    if parent:
        followups = parent.get("followups", []) + followups

    slug = f"{slugify(title)}-{jid}"
    BRIEFS_DIR.mkdir(parents=True, exist_ok=True)
    brief_path = BRIEFS_DIR / f"{slug}.md"
    brief_path.write_text(build_brief(title, url, text, followups, winner_concept(parent) if parent else None))

    opts = payload.get("options") or {}
    args = [str(brief_path),
            "-k", str(int(opts.get("topk", 1))),
            "--shots", str(int(opts.get("shots", 3))),
            "-m", str(opts.get("model", "kling-v4")),
            "-q", str(opts.get("quality", "draft")),
            "--budget", str(float(opts.get("budget", 15)))]
    if opts.get("skipVideo"):
        args.append("--skip-video")
    if opts.get("humanMix"):
        args.append("--human-mix")

    image = payload.get("image")
    if image and image.get("dataUrl", "").startswith("data:"):
        head, b64 = image["dataUrl"].split(",", 1)
        ext = {"image/png": ".png", "image/webp": ".webp"}.get(head[5:].split(";")[0], ".jpg")
        UPLOADS.mkdir(parents=True, exist_ok=True)
        img_path = UPLOADS / f"{slug}{ext}"
        img_path.write_bytes(base64.b64decode(b64))
        args += ["--product-image", str(img_path)]
    elif parent and parent.get("image_arg"):
        args += ["--product-image", parent["image_arg"]]

    job = {"id": jid, "slug": slug, "title": title, "url": url, "brief": text, "followups": followups,
           "parent": parent["id"] if parent else None, "brief_path": str(brief_path),
           "image_arg": args[args.index("--product-image") + 1] if "--product-image" in args else None,
           "cmd": CMD + args, "lines": [], "stage": -1, "status": "running", "started": time.time(),
           "ended": None, "run_dir": None, "final": None, "winner": None, "voiceover": None,
           "progress": None, "skip_video": bool(opts.get("skipVideo")), "demo": DEMO,
           "thoughts": [], "stats": {"model": str(opts.get("model", "minimax-h3")), "quality": str(opts.get("quality", "draft"))},
           "product_img": None}
    with LOCK:
        JOBS[jid] = job
    think(job, "stage", f"Booting Tesseract for {title}")
    threading.Thread(target=demo_runner if DEMO else runner, args=(job,), daemon=True).start()
    if not DEMO:
        threading.Thread(target=watcher, args=(job,), daemon=True).start()
    return job


def on_line(job: dict, raw: str) -> None:
    line = raw.rstrip("\n")
    text = TAG.sub("", line).strip()
    new_stage = None
    with LOCK:
        job["lines"].append(line)
        for rx, idx in STAGE_RULES:
            if rx.search(text):
                if idx > job["stage"]:
                    new_stage = idx
                job["stage"] = max(job["stage"], idx)
                break
        if m := re.match(r"run \S+ .*-> (.+)$", text):
            p = Path(m.group(1).strip())
            job["run_dir"] = str(p if p.is_absolute() else REPO / p)
        if m := re.match(r"\[(\d+)/(\d+)\]", text):
            job["progress"] = [int(m.group(1)), int(m.group(2))]
        if m := re.match(r"5\. winner (\S+)", text):
            job["winner"] = m.group(1)
        if m := re.match(r"6\. finished: VO=(.+?) \(", text):
            job["voiceover"] = m.group(1).strip("'\"")
        elif m := re.match(r"6\. finished: sung jingle (.+?); card=", text):
            job["voiceover"] = "♪ " + m.group(1).strip("'\"") + " (sung)"
        if m := re.match(r"also finished: (.+)$", text):
            job["extra_finals"] = [str(Path(x.strip()) if Path(x.strip()).is_absolute() else REPO / x.strip())
                                   for x in m.group(1).split(",") if x.strip()]
        if m := re.match(r"final -> (\S+)", text):
            p = Path(m.group(1))
            job["final"] = str(p if p.is_absolute() else REPO / p)
    if new_stage is not None:
        think(job, "stage", STAGE_THOUGHTS[new_stage])
    if m := re.match(r"\[(\d+)/(\d+)\] (\S+): (.*)", text):
        think(job, "render" if m.group(4).startswith("ok") else "reject", f"Render {m.group(1)}/{m.group(2)} {m.group(3)}: {m.group(4)}")
    elif m := re.match(r"5\. winner (\S+) \(score ([\d.]+)\)", text):
        think(job, "final", f"Winner: {m.group(1)} at {m.group(2)}")
    elif m := re.match(r"6\. finished: VO=(.+?) \(", text):
        think(job, "final", f"Voice-over: {m.group(1)}")
    elif m := re.match(r"6\. finished: sung jingle (.+?); card=(.*)", text):
        think(job, "final", f"Sung jingle: {m.group(1)} · end card {m.group(2)}")
    elif m := re.match(r"3b\. (.*)", text):
        think(job, "judge", m.group(1))
    elif m := re.match(r"4\. render plan: (.*)", text):
        think(job, "render", f"Render plan: {m.group(1)}")
    elif text.startswith("!") or "failed" in text.lower():
        think(job, "warn", text.lstrip("! "))


def finalize(job: dict, ok: bool) -> None:
    with LOCK:
        if not job["final"]:
            for cand in ([Path(job["run_dir"]) / "final.mp4"] if job["run_dir"] else []) + \
                        [OUTPUTS / job["slug"] / "final.mp4"]:
                if cand.is_file():
                    job["final"] = str(cand)
                    break
        job["ended"] = time.time()
        job["status"] = "done" if ok and (job["final"] or job["skip_video"]) else "failed"
        if job["status"] == "done":
            job["stage"] = 7


def runner(job: dict) -> None:
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    try:
        proc = subprocess.Popen(job["cmd"], cwd=REPO, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
    except FileNotFoundError as e:
        on_line(job, f"!!! could not start {job['cmd'][0]!r}: {e}. Is uv installed? "
                     f"Set TESSERACT_CMD to override (e.g. 'python3 -m noslop').")
        finalize(job, False)
        return
    job["proc"] = proc
    for line in proc.stdout:
        on_line(job, line)
    finalize(job, proc.wait() == 0)


def demo_runner(job: dict) -> None:
    """Fake run with the real log shape, so the UI can be shown without spending credit."""
    lib = library()
    script = [
        (1.0, f"run demo{job['id']}  seed=42  -> outputs/{job['slug']}/runs/demo"),
        (1.5, f"0. product reference: {job['url'] or 'none (text-to-video)'}"),
        (1.5, "1. insights: 5321 chars"),
        (2.0, "1b. brief read: 10 obvious ideas banned"),
        (3.0, "2. generated 20 prompts (avoiding 0 earlier concepts)"),
        (3.0, "3. judged 20; shortlisted 3:"),
        (0.3, "   p07  8.40  [object_only] Product as the world: tiny crews service a giant version of it"),
        (0.3, "   p02  8.10  [comedy] Loophole: a bold claim, undercut three times"),
        (0.3, "   p13  7.90  [hero_problem_solver] One specific person, one visible problem"),
        (1.0, "4. render plan: 3 prompts x 1 models = 3 videos, est $2.70"),
        (3.0, "  [1/3] p07__minimax-h3: ok"), (2.5, "  [2/3] p02__minimax-h3: ok"),
        (2.5, "  [3/3] p13__minimax-h3: ok"),
        (1.5, "5. winner p07 (score 8.40)"),
        (2.0, "6. finished: VO='Built for the hard way.' (confident) card='Brand'/'Tagline' @ top"),
    ]
    t = job["title"]
    demo_thoughts = {
        3: [("fact", "Brief type: product"), ("fact", f"What it does on camera: {t} doing its one job, visibly, in under two seconds"),
            ("fact", "Audience: people who notice craft and hate being sold to"),
            ("reject", "Slow-motion hero shot of the product on a pedestal"), ("reject", "Montage of happy people using it"),
            ("reject", "Voice-over listing features over stock footage"), ("reject", "Ending on a logo with an inspirational slogan"),
            ("idea", "See-and-say moment: the product's own sound becomes the beat")],
        4: [("idea", "p02 [comedy] A bold claim, undercut three times, each time more absurdly"),
            ("twist", "p02 twist: the product wins the argument without a word"),
            ("idea", "p07 [object_only] Product as the world: tiny crews service a giant version of it"),
            ("twist", "p07 twist: the crew is building the ad you are watching"),
            ("idea", "p13 [hero_problem_solver] One specific person, one visible problem, one turn")],
        5: [("judge", "p07 scored 8.4: the first frame is impossible to scroll past"), ("judge", "p02 scored 8.1: retellable in one sentence"),
            ("reject", "p11 5.2: could be an ad for any brand")],
    }
    with LOCK:
        job["stats"].update({"banned": 4})
    for i, (delay, line) in enumerate(script):
        time.sleep(delay)
        on_line(job, line)
        for kind, txt in demo_thoughts.get(i, []):
            time.sleep(0.35); think(job, kind, txt)
        if i == 4:
            with LOCK: job["stats"].update({"storyboards": 20})
        if i == 5:
            with LOCK: job["stats"].update({"best": 8.4})
    if lib and not job["skip_video"]:
        on_line(job, f"   final -> {lib[0]['path']}  (demo: showing an earlier final)")
    finalize(job, True)


def public(job: dict) -> dict:
    keys = ["id", "title", "url", "brief", "followups", "parent", "stage", "status", "started", "ended",
            "winner", "voiceover", "progress", "skip_video", "demo"]
    with LOCK:
        d = {k: job.get(k) for k in keys}
        d["has_video"] = bool(job.get("final"))
        d["videos"] = (1 if job.get("final") else 0) + len(job.get("extra_finals") or [])
        d["has_trace"] = bool(trace_path(job))
        d["lines"] = len(job["lines"])
        d["stats"] = dict(job.get("stats") or {})
        d["product_img"] = job.get("product_img")
    d["stages"] = STAGES
    return d


def trace_path(job: dict) -> Path | None:
    for cand in ([Path(job["run_dir"]) / "traces.json"] if job.get("run_dir") else []) + \
                [OUTPUTS / job["slug"] / "traces.json"]:
        if cand.is_file():
            return cand
    return None


def library() -> list[dict]:
    out = []
    for f in sorted(OUTPUTS.glob("*/final*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True):
        if f.name.endswith("_raw.mp4"):
            continue
        tr = f.parent / "traces.json"
        out.append({"slug": f.parent.name, "path": str(f.relative_to(REPO)), "mtime": f.stat().st_mtime,
                    "trace": str(tr.relative_to(REPO)) if tr.is_file() else None})
    return out


def sample_briefs() -> list[dict]:
    out = []
    for f in sorted((REPO / "briefs").glob("*.md")):
        out.append({"name": f.stem, "text": f.read_text(encoding="utf-8")})
    return out


# --------------------------------------------------------------------------- http

class Handler(BaseHTTPRequestHandler):
    server_version = "Tesseract/1.0"

    def log_message(self, fmt, *args):  # keep the console for the pipeline
        pass

    def _json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: Path, ctype: str | None = None):
        if not path.is_file():
            return self._json({"error": "not found"}, 404)
        size = path.stat().st_size
        ctype = ctype or {".html": "text/html; charset=utf-8", ".svg": "image/svg+xml", ".mp4": "video/mp4",
                          ".json": "application/json", ".png": "image/png", ".js": "text/javascript"}.get(
            path.suffix, "application/octet-stream")
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        if rng and (m := re.match(r"bytes=(\d*)-(\d*)", rng)):
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
            else:  # suffix range: last N bytes
                start = max(0, size - int(m.group(2)))
            end = min(end, size - 1)
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with path.open("rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 16, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                left -= len(chunk)

    def do_GET(self):
        u = urlparse(self.path)
        parts = [p for p in u.path.split("/") if p]
        q = parse_qs(u.query)
        if not parts:
            return self._file(WEB / "index.html")
        if parts == ["logo.svg"]:
            return self._file(WEB / "logo.svg")
        if parts == ["trace"]:  # trace viewer: /trace?job=<id> or /trace?path=outputs/<brief>/traces.json
            return self._file(WEB / "trace.html")
        if parts == ["api", "config"]:
            return self._json({"demo": DEMO, "cmd": " ".join(CMD), "stages": STAGES})
        if parts == ["api", "jobs"]:  # every job this server has run, newest first (for "Recent runs")
            with LOCK:
                jobs = sorted(JOBS.values(), key=lambda j: j.get("started") or 0, reverse=True)
            return self._json([public(j) for j in jobs])
        if parts == ["api", "library"]:
            return self._json(library())
        if parts == ["api", "briefs"]:
            return self._json(sample_briefs())
        if parts == ["api", "file"]:  # only files under outputs/
            p = (REPO / unquote(q.get("path", [""])[0])).resolve()
            if OUTPUTS.resolve() not in p.parents:
                return self._json({"error": "forbidden"}, 403)
            return self._file(p)
        if len(parts) >= 3 and parts[:2] == ["api", "jobs"]:
            job = JOBS.get(parts[2])
            if not job:
                return self._json({"error": "no such job"}, 404)
            if len(parts) == 3:
                return self._json(public(job))
            if parts[3] == "video" and job.get("final"):
                n = int(q.get("n", ["1"])[0] or 1)
                vids = [job["final"]] + list(job.get("extra_finals") or [])
                return self._file(Path(vids[min(max(n, 1), len(vids)) - 1]))
            if parts[3] == "trace":
                tp = trace_path(job)
                return self._file(tp) if tp else self._json({"error": "no trace yet"}, 404)
            if parts[3] == "events":
                return self._events(job, int(q.get("from", ["0"])[0]))
        return self._json({"error": "not found"}, 404)

    def _events(self, job: dict, sent: int):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        last_state = None
        tsent = 0
        try:
            while True:
                with LOCK:
                    new = job["lines"][sent:]
                    new_t = job["thoughts"][tsent:]
                    done = job["status"] != "running"
                for line in new:
                    self.wfile.write(f"event: line\ndata: {json.dumps(line)}\n\n".encode())
                for th in new_t:
                    self.wfile.write(f"event: thought\ndata: {json.dumps(th)}\n\n".encode())
                sent += len(new); tsent += len(new_t)
                new = new or new_t
                state = public(job)
                if state != last_state:
                    self.wfile.write(f"event: state\ndata: {json.dumps(state)}\n\n".encode())
                    last_state = state
                self.wfile.flush()
                if done and not new:
                    self.wfile.write(b"event: end\ndata: {}\n\n")
                    self.wfile.flush()
                    return
                time.sleep(0.4)
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_POST(self):
        u = urlparse(self.path)
        parts = [p for p in u.path.split("/") if p]
        length = int(self.headers.get("Content-Length") or 0)
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            return self._json({"error": "bad json"}, 400)
        if parts == ["api", "jobs"]:
            if not (payload.get("title") or payload.get("parent")):
                return self._json({"error": "give the brand or product a name"}, 400)
            return self._json(public(new_job(payload)))
        if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "cancel":
            job = JOBS.get(parts[2])
            if job and job.get("proc") and job["status"] == "running":
                job["proc"].terminate()
                on_line(job, "!!! cancelled from the web app")
            return self._json({"ok": True})
        return self._json({"error": "not found"}, 404)


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    srv.daemon_threads = True
    url = f"http://localhost:{PORT}"
    print(f"Tesseract running at {url}  ({'DEMO mode: no spend' if DEMO else 'live: ' + ' '.join(CMD)})")
    if not DEMO and not (REPO / ".env").exists() and not os.environ.get("FAL_KEY"):
        print("  ! no .env / FAL_KEY found - real runs will fail. Copy .env.example to .env and add FAL_KEY.")
    if os.environ.get("TESSERACT_NO_BROWSER") != "1":
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
        sys.exit(0)


if __name__ == "__main__":
    main()
