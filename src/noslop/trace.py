"""traces.json writer matching traces.example.json, flushed after every step."""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Step:
    def __init__(self, tracer: "Tracer", step_id: str, name: str, model: str | None, inputs: dict, prompt: str | None):
        self._tracer = tracer
        self.data: dict[str, Any] = {
            "id": step_id,
            "name": name,
            "model": model,
            "inputs": inputs,
            "prompt": prompt,
            "tool_calls": [],
            "outputs": {},
            "duration_ms": 0,
        }

    def tool_call(self, tool: str, arguments: dict, result: Any) -> None:
        with self._tracer._lock:
            self.data["tool_calls"].append({"tool": tool, "arguments": arguments, "result": result})

    def output(self, **outputs: Any) -> None:
        self.data["outputs"].update(outputs)


class Tracer:
    def __init__(self, brief_path: str, out_path: Path):
        self.out_path = out_path
        self._lock = threading.Lock()
        self._counter = 0
        self.doc: dict[str, Any] = {
            "brief": brief_path,
            "output_video": None,
            "started_at": _now(),
            "finished_at": None,
            "config": {},
            "steps": [],
        }

    @contextmanager
    def step(self, name: str, *, model: str | None = None, inputs: dict | None = None, prompt: str | None = None) -> Iterator[Step]:
        with self._lock:
            self._counter += 1
            sid = f"step-{self._counter}"
        st = Step(self, sid, name, model, inputs or {}, prompt)
        t0 = time.monotonic()
        try:
            yield st
        except BaseException as e:  # incl. CancelledError (e.g. a prompt batch dropped at the deadline)
            st.data["outputs"]["error"] = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
            raise
        finally:
            st.data["duration_ms"] = int((time.monotonic() - t0) * 1000)
            with self._lock:
                self.doc["steps"].append(st.data)
            self.flush()

    def flush(self) -> None:
        with self._lock:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.out_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.doc, indent=2, default=str), encoding="utf-8")
            tmp.replace(self.out_path)

    def finish(self, output_video: str | None) -> None:
        self.doc["output_video"] = output_video
        self.doc["finished_at"] = _now()
        self.flush()
