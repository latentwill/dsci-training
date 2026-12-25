"""Atomic, versioned training state, separate from inference safetensors.

Only complete, hash-verified checkpoint directories are eligible for resume.
Partial directories left by a killed process are ignored and never promoted.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
import hashlib
import importlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping
import uuid


def _sync_directory(path: Path) -> None:
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Serialize before creating any file; NaN/Infinity are not JSON records.
    encoded = json.dumps(value, indent=2, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n"
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def semantic_fingerprint(config: Mapping[str, Any]) -> str:
    # Display/record destinations and save cadence do not alter optimization.
    ignored = {"output", "save_every", "preview_every", "origins", "provenance", "dry_run", "resume"}
    semantic = {key: value for key, value in config.items() if key not in ignored}
    return hashlib.sha256(json.dumps(semantic, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class RunLock(AbstractContextManager):
    """Kernel-backed lock; automatically released even on hard process death."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.stream: Any = None

    def __enter__(self) -> RunLock:
        self.directory.mkdir(parents=True, exist_ok=True)
        self.stream = (self.directory / ".run.lock").open("a+b")
        try:
            if os.name == "nt":
                import msvcrt
                self.stream.seek(0)
                if self.stream.read(1) == b"":
                    self.stream.write(b"\0")
                    self.stream.flush()
                self.stream.seek(0)
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.stream.close()
            self.stream = None
            raise RuntimeError(f"Run directory is active in another process: {self.directory}") from exc
        return self

    def __exit__(self, *args: Any) -> None:
        if self.stream is not None:
            if os.name == "nt":
                import msvcrt
                self.stream.seek(0)
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
            self.stream.close()
            self.stream = None


class CheckpointStore:
    def __init__(self, run_directory: str | Path) -> None:
        self.root = Path(run_directory) / "checkpoints"

    def save(self, state: Mapping[str, Any], *, step: int, fingerprint: str) -> Path:
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("Checkpoint step must be a nonnegative integer")
        torch = importlib.import_module("torch")
        self.root.mkdir(parents=True, exist_ok=True)
        identifier = f"step-{step:09d}-{uuid.uuid4().hex[:12]}"
        temporary = self.root / f".{identifier}.partial"
        temporary.mkdir()
        payload = temporary / "state.pt"
        with payload.open("wb") as stream:
            torch.save(dict(state), stream)
            stream.flush()
            os.fsync(stream.fileno())
        marker = {"schema_version": 1, "step": step, "fingerprint": fingerprint,
                  "payload": "state.pt", "sha256": file_digest(payload)}
        atomic_json(temporary / "complete.json", marker)
        destination = self.root / identifier
        os.replace(temporary, destination)
        _sync_directory(self.root)
        atomic_json(self.root / "latest.json", {"schema_version": 1, "checkpoint": identifier})
        return destination

    def latest(self) -> Path:
        candidates: list[tuple[int, int, Path]] = []
        if self.root.exists():
            for directory in self.root.glob("step-*"):
                try:
                    marker = self._marker(directory)
                    if file_digest(directory / "state.pt") != marker["sha256"]:
                        continue
                    candidates.append((marker["step"], directory.stat().st_mtime_ns, directory))
                except (OSError, ValueError, KeyError, TypeError):
                    continue
        if not candidates:
            raise FileNotFoundError(f"No complete, valid checkpoint exists in {self.root}")
        return max(candidates, key=lambda item: (item[0], item[1]))[2]

    @staticmethod
    def _marker(directory: Path) -> dict[str, Any]:
        marker = json.loads((directory / "complete.json").read_text(encoding="utf-8"))
        if marker.get("schema_version") != 1 or marker.get("payload") != "state.pt":
            raise ValueError(f"Unsupported checkpoint format: {directory}")
        step = marker.get("step")
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("Invalid checkpoint update count")
        return marker

    def load(self, *, fingerprint: str, path: str | Path | None = None, map_location: Any = "cpu") -> dict[str, Any]:
        directory = self.latest() if path is None else Path(path)
        marker = self._marker(directory)
        if marker.get("fingerprint") != fingerprint:
            raise ValueError("Resume configuration differs from the saved semantic fingerprint")
        payload = directory / "state.pt"
        if file_digest(payload) != marker["sha256"]:
            raise ValueError(f"Checkpoint integrity check failed: {payload}")
        torch = importlib.import_module("torch")
        # tensors/primitives only: checkpoint files must not execute pickle globals.
        state = torch.load(payload, map_location=map_location, weights_only=True)
        if not isinstance(state, dict) or state.get("schema_version") != 1:
            raise ValueError("Unsupported training-state schema")
        if state.get("updates") != marker["step"]:
            raise ValueError("Checkpoint payload and completion marker disagree")
        return state
