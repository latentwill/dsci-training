from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from dsci_training.engine import run_training
from dsci_training.run_state import CancellationToken


class _Manifest:
    fingerprint = "0" * 64
    train_records = (object(), object())

    def write(self, path: Path) -> Path:
        path.write_text("{}\n", encoding="utf-8")
        return path

    def to_dict(self) -> dict[str, str]:
        return {"fingerprint": self.fingerprint}


class _Adapter:
    def __init__(
        self,
        cancellation: CancellationToken | None = None,
        *,
        memory_profile: str = "standard",
        peak_bytes: int = 0,
    ) -> None:
        self.dataset_manifest = _Manifest()
        self.cancellation = cancellation
        self.loss_calls = 0
        self.memory_stages: list[str | None] = []
        self.memory_profile = memory_profile
        self.peak_bytes = peak_bytes
        self.identity = {"model": "test"}
        self.frozen = torch.nn.Linear(1, 1)
        self.frozen.requires_grad_(False)
        self.exported: list[tuple[Path, int]] = []

    def memory_report(self, *, stage: str | None = None) -> dict[str, object]:
        self.memory_stages.append(stage)
        return {
            "profile": self.memory_profile,
            "budget_bytes": 20 * 1024**3 if self.memory_profile == "low" else None,
            "peak_allocated_bytes": self.peak_bytes,
            "peak_reserved_bytes": self.peak_bytes,
            "peak_bytes": self.peak_bytes,
            "within_budget": self.peak_bytes <= 20 * 1024**3,
        }

    def validate_config(self, config: dict[str, object]) -> None:
        return None

    def prepare(self, config: dict[str, object]) -> None:
        return None

    def initialize_bank(self, config: dict[str, object]):
        return torch.nn.Parameter(torch.tensor([0.0], dtype=torch.float32))

    def iter_batches(self, config: dict[str, object]):
        while True:
            yield {"image_exposures": 1}

    def loss(self, batch: dict[str, int], bank, *, generator):
        self.loss_calls += 1
        if self.cancellation is not None and self.loss_calls == 2:
            self.cancellation.request(2)
        return (bank - 1).square().sum()

    def frozen_parameters(self):
        return list(self.frozen.parameters())

    def export_native(self, bank, metadata: dict[str, object], destination: Path, *, overwrite: bool = False) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"test artifact")
        self.exported.append((destination, int(metadata["updates"])))
        return destination

    def state_dict(self) -> dict[str, str]:
        return {"adapter": "test"}

    def load_state_dict(self, state: dict[str, str]) -> None:
        assert state == {"adapter": "test"}


def _config(output: Path) -> dict[str, object]:
    return {
        "model": "anima",
        "data": "unused",
        "output": str(output),
        "steps": 3,
        "tokens": 1,
        "lr": 0.1,
        "optimizer": "adamw",
        "schedule": "linear",
        "warmup_steps": 0,
        "lr_end_ratio": 0.0,
        "batch_size": 1,
        "accumulation": 1,
        "save_every": 1,
        "preview_every": 0,
        "seed": 12,
        "max_grad_norm": 1.0,
        "precision": "float32",
        "weight_decay": 0.0,
        "memory": "auto",
        "device": "cpu",
    }


def test_interrupted_run_exports_safetensors_and_resumes_cleanly(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    config = _config(run_dir)
    token = CancellationToken()
    cancelled = run_training(config, adapter=_Adapter(token), cancellation=token)
    assert cancelled["status"] == "cancelled"
    assert cancelled["updates"] == 2
    assert (run_dir / "initial.safetensors").is_file()
    assert (run_dir / "checkpoints" / "step-000001.safetensors").is_file()
    assert (run_dir / "checkpoints" / "step-000002.safetensors").is_file()

    completed = run_training(config, resume=True, adapter=_Adapter())
    assert completed["status"] == "completed"
    assert completed["updates"] == 3
    assert (run_dir / "checkpoints" / "step-000003.safetensors").is_file()
    assert (run_dir / "final.safetensors").is_file()


def test_low_memory_telemetry_above_20gib_does_not_abort_training(tmp_path: Path) -> None:
    config = _config(tmp_path / "run")
    config["memory"] = "low"
    adapter = _Adapter(memory_profile="low", peak_bytes=20 * 1024**3 + 1)
    result = run_training(config, adapter=adapter)
    assert result["status"] == "completed"
    assert result["memory"]["prepared"]["within_budget"] is False
    assert "prepared" in adapter.memory_stages
    assert "step" in adapter.memory_stages


def test_native_only_fields_do_not_change_existing_common_run_identity(tmp_path) -> None:
    from dsci_training.config import TrainingConfig, resolve_config

    legacy = resolve_config(overrides=_config(tmp_path / "run")).to_dict()
    legacy.pop("backend_config", None)
    legacy.pop("stop_after", None)
    token = CancellationToken()
    stopped = run_training(legacy, adapter=_Adapter(token), cancellation=token)
    assert stopped["updates"] == 2
    resumed = run_training(TrainingConfig.from_dict(legacy), resume=True, adapter=_Adapter())
    assert resumed["status"] == "completed"
    assert resumed["updates"] == 3
