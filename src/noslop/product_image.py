"""Stage 0: find a product reference photo for the brief.

brief URL -> candidate images from the page (og/twitter meta, JSON-LD, <img>) ->
download + size filter -> vision LLM picks the cleanest product shot and describes it ->
upload to fal storage -> reference-to-video renders keep the product's real look.

Cached per brief in outputs/<slug>/product/ so reruns don't pay again.
Any failure returns None and the pipeline falls back to plain text-to-video.
"""

from __future__ import annotations

import asyncio
import io
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse

import fal_client
import httpx
from PIL import Image
from pydantic import BaseModel

from . import llm
from .trace import Tracer
from .types import Brief

VISION = "openrouter/router/vision"
# generic browser UA: many brand sites 403 obvious bots
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "en-GB,en;q=0.9",
}
SKIP_URL = re.compile(r"(favicon|sprite|logo|icon|badge|avatar|placeholder|pixel|tracking|\.svg|\.gif)(\b|$|\?)", re.I)
MAX_CANDIDATES = 12
MAX_FETCH = 45  # candidate URLs downloaded per page
# image URLs anywhere in the page, incl. JSON inside <script> (JS-built sites like nike.com put them there)
SCRIPT_IMG = re.compile(r'https?:(?:\\?/){2}[^\s"\'<>()\\]+?\.(?:jpe?g|png|webp|avif)(?:\?[^\s"\'<>()\\]*)?', re.I)
MIN_SIDE = 400
MAX_BYTES = 15_000_000


class ProductRef(BaseModel):
    source_url: str = ""  # where the image came from ("" = no product photo, logo only)
    fal_url: str = ""  # uploaded copy used by the video models
    local_path: str = ""
    width: int = 0
    height: int = 0
    description: str  # what the product looks like, fed into prompt generation
    # brand mark (logo) found on the page, passed as an extra reference so the model doesn't invent one
    logo_source_url: str = ""
    logo_fal_url: str = ""


class _ImgParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.meta: list[str] = []
        self.imgs: list[str] = []
        self.jsonld: list[str] = []
        self._in_ld = False

    def handle_starttag(self, tag, attrs):
        a = {k.lower(): (v or "") for k, v in attrs}
        if tag == "meta" and (a.get("property") or a.get("name", "")).lower() in (
            "og:image", "og:image:secure_url", "og:image:url", "twitter:image", "twitter:image:src",
        ):
            self.meta.append(a.get("content", ""))
        elif tag == "link" and a.get("rel", "").lower() == "image_src":
            self.meta.append(a.get("href", ""))
        elif tag in ("img", "source"):
            for key in ("srcset", "data-srcset"):  # largest srcset entry
                if a.get(key):
                    entries = [e.strip().split(" ") for e in a[key].split(",") if e.strip()]
                    def width(e):
                        try:
                            return float(e[1].rstrip("wx")) if len(e) > 1 else 0.0
                        except ValueError:
                            return 0.0
                    self.imgs.append(max(entries, key=width)[0])
                    break
            else:
                for key in ("src", "data-src", "data-original"):
                    if a.get(key) and not a[key].startswith("data:"):
                        self.imgs.append(a[key])
                        break
        elif tag == "script" and a.get("type", "").lower() == "application/ld+json":
            self._in_ld = True

    def handle_endtag(self, tag):
        if tag == "script":
            self._in_ld = False

    def handle_data(self, data):
        if self._in_ld:
            self.jsonld.append(data)


def _jsonld_images(blobs: list[str]) -> list[str]:
    out: list[str] = []

    def walk(node):
        if isinstance(node, dict):
            img = node.get("image")
            if isinstance(img, str):
                out.append(img)
            elif isinstance(img, list):
                out.extend(i if isinstance(i, str) else (i or {}).get("url", "") for i in img)
            elif isinstance(img, dict):
                out.append(img.get("url", ""))
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    for b in blobs:
        try:
            walk(json.loads(b))
        except json.JSONDecodeError:
            continue
    return out


def brief_url(brief: Brief) -> str | None:
    m = re.search(r"^URL:\s*(\S+)", brief.text, re.M)
    return m.group(1) if m else None


def extract_candidates(html: str, page_url: str) -> list[str]:
    """Image URLs in priority order: meta tags, JSON-LD product images, then <img> in page order."""
    p = _ImgParser()
    p.feed(html)
    seen, out = set(), []
    unescaped = html.replace("\\u002F", "/").replace("\\/", "/")
    in_scripts = [m.group(0) for m in SCRIPT_IMG.finditer(unescaped)]
    for raw in [*p.meta, *_jsonld_images(p.jsonld), *p.imgs, *in_scripts]:
        if not raw:
            continue
        url = urljoin(page_url, raw.strip())
        if urlparse(url).scheme not in ("http", "https") or SKIP_URL.search(url) or url in seen:
            continue
        seen.add(url)
        out.append(url)
    return out


def _ahash(data: bytes) -> int:
    with Image.open(io.BytesIO(data)) as im:
        g = im.convert("L").resize((8, 8))
        px = list(g.getdata())
    avg = sum(px) / 64
    return sum(1 << i for i, p in enumerate(px) if p > avg)


def dedupe(images: list[tuple[str, bytes, int, int]]) -> list[tuple[str, bytes, int, int]]:
    """Collapse the same picture served at several sizes/URLs; keep the biggest under 5 MB."""
    kept: list[tuple[int, tuple[str, bytes, int, int]]] = []
    for img in images:
        h = _ahash(img[1])
        for i, (kh, k) in enumerate(kept):
            if bin(h ^ kh).count("1") <= 5:
                if img[2] * img[3] > k[2] * k[3] and len(img[1]) < 5_000_000:
                    kept[i] = (kh, img)
                break
        else:
            kept.append((h, img))
    return [k for _, k in kept]


async def _fetch_image(client: httpx.AsyncClient, url: str) -> tuple[str, bytes, int, int] | None:
    try:
        r = await client.get(url)
        if r.status_code != 200 or not r.headers.get("content-type", "").startswith("image/") or len(r.content) > MAX_BYTES:
            return None
        with Image.open(io.BytesIO(r.content)) as im:
            w, h = im.size
        if min(w, h) < MIN_SIDE or max(w, h) / min(w, h) > 2.5:  # tiny or banner-shaped
            return None
        return url, r.content, w, h
    except Exception:
        return None


PICK_PROMPT = """These are {n} images scraped from the product page for this brief:

{brief}

Pick the ONE image that best shows the product itself, to be used as a reference photo so a video model
reproduces the product's real appearance. Prefer: the actual product (not packaging-only unless it IS the product),
fully visible, clean/plain background, sharp, well lit, no heavy text overlays, no collage. Reject lifestyle shots
where the product is small, banners, logos, screenshots of unrelated UI, and people-only photos.
For a brand or service with no single physical product (e.g. a sportswear brand, an app), pick the image that most
clearly shows its signature product, or answer -1 if none is suitable.

Separately, if one image shows the brand's LOGO / brand mark cleanly and large (e.g. the mark alone on a plain
background), give its index as logo_index, else -1. It is used only so the video model draws the mark correctly.

Images are numbered 0..{last} in the order given.
Return ONLY JSON: {{"index": <int or -1>, "logo_index": <int or -1>, "reason": "<short>", "description": "<2-3
sentences describing the product's physical appearance in the chosen image: shape, materials, colours, distinctive
details; "" if index is -1>"}}"""


async def find_product_ref(brief: Brief, out_dir: Path, tracer: Tracer, *, refresh: bool = False,
                           override: Path | None = None) -> ProductRef | None:
    cache = out_dir / "product.json"
    icon = await ensure_brand_icon(brief, out_dir)  # for the end card; also on cached briefs
    if cache.is_file() and not refresh and override is None:
        ref = ProductRef.model_validate_json(cache.read_text(encoding="utf-8"))
        with tracer.step("product-reference", inputs={"cached": True}) as st:
            st.output(**ref.model_dump(), brand_icon=str(icon) if icon else None)
        return ref

    url = brief_url(brief)
    with tracer.step("product-reference", model=VISION, inputs={"page": url, "override": str(override) if override else None}) as st:
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            logo = None
            if override is not None:
                data = override.read_bytes()
                with Image.open(io.BytesIO(data)) as im:
                    w, h = im.size
                chosen = (str(override), data, w, h)
                description = ""
            else:
                if not url:
                    st.output(skipped="brief has no URL")
                    return None
                async with httpx.AsyncClient(headers=HEADERS, timeout=20, follow_redirects=True) as client:
                    page = await client.get(url)
                    st.tool_call("http.get", {"url": url}, {"status": page.status_code, "bytes": len(page.content)})
                    if page.status_code != 200:
                        st.output(skipped=f"page returned HTTP {page.status_code}")
                        return None
                    cands = extract_candidates(page.text, str(page.url))
                    fetched = await asyncio.gather(*(_fetch_image(client, c) for c in cands[:MAX_FETCH]))
                usable = dedupe([f for f in fetched if f])[:MAX_CANDIDATES]
                st.output(candidates_found=len(cands), usable=[{"url": u, "w": w, "h": h} for u, _, w, h in usable])
                if not usable:
                    st.output(skipped="no usable images on page")
                    return None
                idx, description, logo_idx = await _pick(brief, [u for u, *_ in usable], st)
                if idx is None and logo_idx is None:
                    return None
                chosen = usable[idx] if idx is not None else None
                logo = usable[logo_idx] if logo_idx is not None and logo_idx != idx else None

            ref = ProductRef(description=description)
            if chosen:
                src, data, w, h = chosen
                local = out_dir / f"reference{_ext(data)}"
                local.write_bytes(data)
                fal_url = await llm.with_retry(lambda: fal_client.upload_file_async(local))
                st.tool_call("fal.upload_file", {"path": str(local)}, {"url": fal_url})
                ref = ProductRef(source_url=src, fal_url=fal_url, local_path=str(local), width=w, height=h,
                                 description=description)
            if override is None and logo:
                lsrc, ldata, *_ = logo
                llocal = out_dir / f"logo{_ext(ldata)}"
                llocal.write_bytes(ldata)
                ref.logo_source_url, ref.logo_fal_url = lsrc, await llm.with_retry(lambda: fal_client.upload_file_async(llocal))
            cache.write_text(ref.model_dump_json(indent=2), encoding="utf-8")
            st.output(chosen=ref.model_dump())
            return ref
        except Exception as e:  # never block the run on this
            st.output(skipped=f"{type(e).__name__}: {e}")
            return None


def find_logo(product_dir: Path) -> list[Path]:
    """End-card logo candidates for a brief, best first: the logo the vision model picked (logo.*), then the site's
    own app icon (icon.*). The card uses the first one that cuts out cleanly."""
    d = Path(product_dir)
    if not d.is_dir():
        return []
    return sorted(d.glob("logo.*")) + sorted(d.glob("icon.*"))


_LINK = re.compile(r"<link\b[^>]*>", re.I)
_ATTR = re.compile(r'(\w[\w-]*)\s*=\s*["\']([^"\']*)["\']')


async def fetch_brand_icon(client: httpx.AsyncClient, html: str, page_url: str, out_dir: Path) -> Path | None:
    """The site's own app icon (web-app manifest, apple-touch-icon or PNG favicon), largest first -> icon.png.
    These are always the brand's own mark, unlike page images (which include customer logo walls)."""
    links = [dict((k.lower(), v) for k, v in _ATTR.findall(tag)) for tag in _LINK.findall(html)]
    cands: list[tuple[int, str]] = []
    for ln in links:
        rel, href = ln.get("rel", "").lower(), ln.get("href", "")
        if not href or href.lower().endswith((".svg", ".ico")):
            continue
        size = max([int(x) for x in re.findall(r"(\d+)x\d+", ln.get("sizes", ""))] or [0])
        if "apple-touch-icon" in rel:
            cands.append((size or 180, urljoin(page_url, href)))
        elif rel in ("icon", "shortcut icon") and size >= 96:
            cands.append((size, urljoin(page_url, href)))
        elif rel == "manifest":
            try:
                man = (await client.get(urljoin(page_url, href))).json()
                for ic in man.get("icons") or []:
                    src = str(ic.get("src") or "")
                    if src and not src.lower().endswith((".svg", ".ico")):
                        sz = max([int(x) for x in re.findall(r"(\d+)x\d+", str(ic.get("sizes", "")))] or [0])
                        cands.append((sz, urljoin(urljoin(page_url, href), src)))
            except Exception:
                pass
    for _, url in sorted(cands, key=lambda c: -c[0]):
        try:
            r = await client.get(url)
            if r.status_code != 200 or not r.headers.get("content-type", "").startswith("image/"):
                continue
            with Image.open(io.BytesIO(r.content)) as im:
                if min(im.size) < 96:
                    continue
                dest = out_dir / "icon.png"
                im.convert("RGBA").save(dest)
                return dest
        except Exception:
            continue
    return None


async def ensure_brand_icon(brief: Brief, out_dir: Path) -> Path | None:
    """Fetch the app icon once per brief (cheap: one page + one image, no LLM)."""
    existing = sorted(Path(out_dir).glob("icon.*")) if Path(out_dir).is_dir() else []
    if existing:
        return existing[0]
    url = brief_url(brief)
    if not url:
        return None
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        async with httpx.AsyncClient(headers=HEADERS, timeout=20, follow_redirects=True) as client:
            page = await client.get(url)
            if page.status_code != 200:
                return None
            return await fetch_brand_icon(client, page.text, str(page.url), out_dir)
    except Exception:
        return None


def _ext(data: bytes) -> str:
    return ".png" if data[:8].startswith(b"\x89PNG") else ".webp" if data[8:12] == b"WEBP" else ".jpg"


async def _pick(brief: Brief, urls: list[str], st) -> tuple[int | None, str, int | None]:
    prompt = PICK_PROMPT.format(n=len(urls), last=len(urls) - 1, brief=brief.text)
    args = {"model": llm.DEFAULT_MODEL, "prompt": prompt, "image_urls": urls, "reasoning": True, "max_tokens": 4000}
    res = await llm.with_retry(lambda: fal_client.subscribe_async(VISION, arguments=args, client_timeout=300))
    st.tool_call(VISION, args, {"output": res.get("output"), "usage": res.get("usage"), "error": res.get("error")})
    if res.get("error"):
        raise RuntimeError(res["error"])
    j = llm.extract_json(res.get("output") or "")

    def valid(v) -> int | None:
        try:
            i = int(v)
        except (TypeError, ValueError):
            return None
        return i if 0 <= i < len(urls) else None

    idx, logo_idx = valid(j.get("index", -1)), valid(j.get("logo_index", -1))
    if idx is None:
        st.output(no_product=f"vision model found no suitable product image: {j.get('reason')}")
    st.output(pick=j)
    return idx, str(j.get("description", "") if idx is not None else ""), logo_idx
