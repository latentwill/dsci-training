"""Schema-versioned JSON worker entry point for isolated or in-process runs."""

from __future__ import annotations

from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
from typing import Any


def _event(kind: str, **values: Any) -> None:
    print(json.dumps({"schema_version": 1, "event": kind, **values}, allow_nan=False), flush=True)


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if len(arguments) != 1:
        print("usage: python -m dsci_training.worker JOB.json", file=sys.stderr)
        return 2
    try:
        path = Path(arguments[0])
        if path.stat().st_size > 1024 * 1024:
            raise ValueError("Worker job exceeds the 1 MiB limit")
        job = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(job, dict) or job.get("schema_version") != 1:
            raise ValueError("Worker requires schema_version: 1")
        unknown = set(job) - {"schema_version", "config", "resume", "dry_run"}
        if unknown:
            raise ValueError(f"Unknown worker job fields: {', '.join(sorted(unknown))}")
        if not isinstance(job.get("config"), dict):
            raise ValueError("Worker config must be an object")
        for name in ("resume", "dry_run"):
            if name in job and type(job[name]) is not bool:
                raise ValueError(f"Worker {name} must be a boolean")
        from .config import TrainingConfig
        from .engine import dry_run, run_training

        config = TrainingConfig.from_dict(job["config"])
        _event("started", model=config.model, resume=job.get("resume", False))
        with redirect_stdout(sys.stderr):
            if job.get("dry_run", False):
                result = dry_run(config)
            else:
                result = run_training(config, resume=job.get("resume", False))
        return (
            128 + (result.get("signal") or 2)
            if isinstance(result, dict) and result.get("status") == "cancelled"
            else 0
        )
    except KeyboardInterrupt:
        _event("error", error_type="KeyboardInterrupt", message="Worker interrupted before a safe training checkpoint")
        return 130
    except Exception as exc:
        _event("error", error_type=type(exc).__name__, message=str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
