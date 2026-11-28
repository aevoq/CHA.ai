"""Console output that stays readable when several briefs run at once: each line gets the brief's tag."""

from __future__ import annotations

import contextvars

_tag: contextvars.ContextVar[str] = contextvars.ContextVar("noslop_log_tag", default="")


def set_tag(tag: str) -> None:
    """Set inside a brief's own task; asyncio copies context into child tasks, so it follows the run."""
    _tag.set(tag)


def say(*args, **kwargs) -> None:
    tag = _tag.get()
    if tag:
        text = " ".join(str(a) for a in args)
        args = ("\n".join(f"[{tag}] {ln}" if ln else ln for ln in text.split("\n")),)
    print(*args, **kwargs, flush=True)
