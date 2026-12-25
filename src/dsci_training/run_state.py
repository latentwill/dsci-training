"""Run records and cooperative cancellation without signal-handler I/O."""

from __future__ import annotations

from contextlib import AbstractContextManager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import threading
from typing import Any

from .checkpoints import atomic_json


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class CancellationToken(AbstractContextManager):
    def __init__(self) -> None:
        self.requested = False
        self.signal_number: int | None = None
        self._previous: dict[int, Any] = {}

    def request(self, signum: int | None = None) -> None:
        self.requested = True
        self.signal_number = signum

    def _handle(self, signum: int, frame: Any) -> None:
        # The loop handles this at an accumulation boundary. No serialization,
        # accelerator calls, lock acquisition, or exceptions in the handler.
        self.request(signum)

    def __enter__(self) -> CancellationToken:
        if threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGINT, signal.SIGTERM):
                self._previous[signum] = signal.getsignal(signum)
                signal.signal(signum, self._handle)
        return self

    def __exit__(self, *args: Any) -> None:
        for signum, handler in self._previous.items():
            signal.signal(signum, handler)
        self._previous.clear()


class RunRecord:
    def __init__(self, directory: Path, *, resume: bool, config: dict[str, Any], fingerprint: str) -> None:
        self.directory = directory
        path = directory / "run.json"
        self.value = json.loads(path.read_text(encoding="utf-8")) if resume and path.exists() else {
            "schema_version": 1, "created_at": utc_now(), "fingerprint": fingerprint,
            "model": config.get("model"), "updates": 0, "microbatches": 0, "image_exposures": 0,
            "planned_updates": config.get("steps"), "resumes": 0,
        }
        if resume:
            self.value["resumes"] = self.value.get("resumes", 0) + 1
        self.update(status="preparing")

    def update(self, **values: Any) -> None:
        self.value.update(values)
        self.value["updated_at"] = utc_now()
        atomic_json(self.directory / "run.json", self.value)

    def metric(self, value: dict[str, Any]) -> None:
        # A hard crash can leave a final partial line; readers should ignore it.
        encoded = json.dumps({"schema_version": 1, "time": utc_now(), **value}, allow_nan=False, sort_keys=True)
        with (self.directory / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(encoded + "\n")
            stream.flush()
            os.fsync(stream.fileno())
