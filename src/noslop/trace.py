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
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def step_cost(data: dict) -> tuple[float, bool]:
    """(USD, estimated?) for one step: fal usage costs reported by tool calls, plus the video estimate for a
    successful render (fal bills only successful generations)."""
    usd, est = 0.0, False
    for tc in data.get("tool_calls", []):
        usage = (tc.get("result") or {}).get("usage") if isinstance(tc.get("result"), dict) else None
        if isinstance(usage, dict) and isinstance(usage.get("cost"), (int, float)):
            usd += usage["cost"]
            est = est or bool(usage.get("estimated"))
    v = (data.get("inputs") or {}).get("est_usd")
    if isinstance(v, (int, float)) and (data.get("outputs") or {}).get("ok") is True:
        usd, est = usd + v, True
    return round(usd, 4), est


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
            "started_at": _now(),
            "start_ms": tracer.elapsed_ms(),  # since the run started: lets a viewer draw parallel work truthfully
            "duration_ms": 0,
        }

    def tool_call(self, tool: str, arguments: dict, result: Any) -> None:
        with self._tracer._lock:
            self.data["tool_calls"].append({"tool": tool, "arguments": arguments, "result": result})

    def output(self, **outputs: Any) -> None:
        with self._tracer._lock:
            self.data["outputs"].update(outputs)


class Tracer:
    def __init__(self, brief_path: str, out_path: Path):
        self.out_path = out_path
        self._lock = threading.RLock()
        self._counter = 0
        self._t0 = time.monotonic()
        self.doc: dict[str, Any] = {
            "brief": brief_path,
            "output_video": None,
            "started_at": _now(),
            "finished_at": None,
            "config": {},
            "steps": [],  # completed steps, in completion order (start_ms gives the real start)
            "running": [],  # steps in progress right now (for live viewers); empty when the run ends
        }

    def elapsed_ms(self) -> int:
        return int((time.monotonic() - self._t0) * 1000)

    @contextmanager
    def step(self, name: str, *, model: str | None = None, inputs: dict | None = None, prompt: str | None = None) -> Iterator[Step]:
        with self._lock:
            self._counter += 1
            sid = f"step-{self._counter}"
        st = Step(self, sid, name, model, inputs or {}, prompt)
        t0 = time.monotonic()
        live = {"id": sid, "name": name, "model": model, "started_at": st.data["started_at"],
                "start_ms": st.data["start_ms"]}
        with self._lock:
            self.doc["running"].append(live)
        self.flush()
        try:
            yield st
        except BaseException as e:  # incl. CancelledError (e.g. a prompt batch dropped at the deadline)
            st.data["outputs"]["error"] = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
            raise
        finally:
            with self._lock:
                st.data["duration_ms"] = int((time.monotonic() - t0) * 1000)
                st.data["cost_usd"], st.data["cost_estimated"] = step_cost(st.data)
                st.data["status"] = "error" if "error" in st.data["outputs"] else "ok"
                self.doc["running"] = [r for r in self.doc["running"] if r["id"] != sid]
                self.doc["steps"].append(st.data)
            self.flush()

    def flush(self) -> None:
        with self._lock:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.out_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.doc, indent=2, default=str), encoding="utf-8")
            tmp.replace(self.out_path)

    def finish(self, output_video: str | None) -> None:
        with self._lock:
            self.doc["output_video"] = output_video
            self.doc["finished_at"] = _now()
            self.doc["duration_ms"] = self.elapsed_ms()
            self.doc["running"] = []
        self.flush()
