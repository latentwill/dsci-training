from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from dsci_training.adapters import create_adapter
from dsci_training.config import LOW_MEMORY_THRESHOLD_BYTES, TrainingConfig, effective_memory_mode, resolve_config
from dsci_training.registry import get_model


def _overrides(tmp_path: Path, model: str, **extra: object) -> dict[str, object]:
    return {
        "model": model,
        "data": str(tmp_path / "data"),
        "output": str(tmp_path / "run"),
        "steps": 3,
        **extra,
    }


def test_alias_resolves_visibly_to_klein_base(tmp_path: Path) -> None:
    config = resolve_config(overrides=_overrides(tmp_path, "flux-klein-9b"))
    assert config.model == "flux-klein-9b-base"
    assert config.revision == "32773329fbe7e81a90ef971740e8ba4b0364ecf3"


def test_winning_defaults_match_paper_experiments(tmp_path: Path) -> None:
    expected = {
        "krea2": (5, 0.0003, "constant"),
        "qwen-image": (5, 0.000185, "one-cycle"),
        "qwen-image-2.1": (4, 0.00075, "constant"),
        "z-image-base": (4, 0.0001, "constant"),
        "z-image-turbo": (4, 0.00015, "constant"),
        "anima": (16, 0.0001, "constant"),
        "flux-klein-9b-base": (16, 0.003, "constant"),
        "flux-klein-9b-distilled": (16, 0.001, "constant"),
    }
    for model_id, (tokens, lr, schedule) in expected.items():
        config = resolve_config(overrides=_overrides(tmp_path, model_id))
        assert config.optimizer == "adamw"
        assert config.tokens == tokens
        assert config.lr == pytest.approx(lr)
        assert config.schedule == schedule
        assert config.memory == "auto"


def test_memory_auto_selects_standard_for_large_cuda_mps_and_cpu(monkeypatch, tmp_path: Path) -> None:
    cpu = resolve_config(overrides=_overrides(tmp_path, "anima", device="cpu"))
    mps = resolve_config(overrides=_overrides(tmp_path, "anima", device="mps"))
    low = resolve_config(overrides=_overrides(tmp_path, "anima", memory="low"))
    assert effective_memory_mode(cpu) == "standard"
    assert effective_memory_mode(mps) == "standard"
    assert effective_memory_mode(low) == "low"

    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(total_memory=LOW_MEMORY_THRESHOLD_BYTES),
    )
    assert effective_memory_mode(_overrides(tmp_path, "anima", device="cuda")) == "standard"

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(total_memory=LOW_MEMORY_THRESHOLD_BYTES - 1),
    )
    assert effective_memory_mode(_overrides(tmp_path, "anima", device="cuda")) == "low"


def test_memory_rejects_unknown_profile(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported memory"):
        resolve_config(overrides=_overrides(tmp_path, "anima", memory="high"))


def test_caption_mode_none_enables_empty_captions_and_revision_is_optional(tmp_path: Path) -> None:
    config = resolve_config(
        overrides=_overrides(tmp_path, "flux-klein-9b-distilled", caption_mode="none", offline=True)
    )
    assert config.allow_empty_captions is True
    assert config.offline is True
    assert config.revision is None
    reloaded = TrainingConfig.from_dict(config.to_dict())
    assert reloaded.caption_mode == "none"


@pytest.mark.parametrize(
    ("model", "revision"),
    [
        ("z-image-base", "04cc4abb7c5069926f75c9bfde9ef43d49423021"),
        ("anima", "f973fc41ec7545364ac9776c2440285f43ff2a30"),
        ("flux-klein-9b-base", "32773329fbe7e81a90ef971740e8ba4b0364ecf3"),
    ],
)
def test_audited_model_revisions_are_resolved_defaults(tmp_path: Path, model: str, revision: str) -> None:
    config = resolve_config(overrides=_overrides(tmp_path, model))
    assert config.revision == revision
    assert config.origins["revision"] == "model-default"


def test_prodigy_uses_its_own_omitted_lr_and_rejects_one_cycle(tmp_path: Path) -> None:
    config = resolve_config(overrides=_overrides(tmp_path, "anima", optimizer="prodigy"))
    assert config.lr == 1.0
    with pytest.raises(ValueError, match="one-cycle"):
        resolve_config(overrides=_overrides(tmp_path, "anima", optimizer="prodigy", schedule="one-cycle"))


def test_config_relative_paths_and_unknown_fields_are_strict(tmp_path: Path) -> None:
    config_path = tmp_path / "job.yaml"
    config_path.write_text(
        "model: anima\ndata: images\noutput: run\nsteps: 4\nresolution: 512\n",
        encoding="utf-8",
    )
    config = resolve_config(config_path=config_path, overrides={"steps": 5})
    assert config.data == tmp_path / "images"
    assert config.output == tmp_path / "run"
    assert config.steps == 5
    with pytest.raises(ValueError, match="Unknown configuration field"):
        resolve_config(overrides={**_overrides(tmp_path, "anima"), "dmag_weight": 1})


def test_registry_rejects_unknown_model() -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        get_model("not-a-dsci-model")


def test_anima_accepts_local_directory_with_or_without_manifest(tmp_path: Path) -> None:
    adapter = create_adapter("anima", SimpleNamespace(revision=None))
    bare = adapter._validate_local_identity(tmp_path)
    assert bare["model"] == "anima"
    assert bare["variant"] == "base-v1.0"

    (tmp_path / "kef-model.json").write_text(
        '{"model_repo": "circlestone-labs/Anima", "model_revision": "f973fc41ec7545364ac9776c2440285f43ff2a30", "variant": "base-v1.0"}',
        encoding="utf-8",
    )
    manifested = adapter._validate_local_identity(tmp_path)
    assert manifested["revision"] == "f973fc41ec7545364ac9776c2440285f43ff2a30"


def test_model_specific_bank_layouts_and_turbo_raw_gain() -> None:
    torch = pytest.importorskip("torch")
    for model in (
        "krea2",
        "qwen-image",
        "qwen-image-2.1",
        "z-image-base",
        "z-image-turbo",
        "anima",
        "flux-klein-9b-base",
        "flux-klein-9b-distilled",
    ):
        adapter = create_adapter(SimpleNamespace(model=model, device="cpu", precision="float32"))
        dimensions, tokens = adapter.spec.bank_dimensions, adapter.spec.default_tokens
        adapter.anchor = torch.zeros((tokens, *dimensions), dtype=torch.float32)
        bank = torch.nn.Parameter(torch.ones((tokens, *dimensions), dtype=torch.float32))
        context = torch.zeros((1, 2, *dimensions), dtype=torch.float32)
        mask = torch.ones((1, 2), dtype=torch.long)
        condition = adapter.inject(context, bank, mask)
        assert condition.context.shape == (1, 2 + tokens, *dimensions)
        assert condition.mask.shape == (1, 2 + tokens)
        assert torch.equal(condition.context[:, 2:], torch.ones_like(condition.context[:, 2:]))
    turbo = create_adapter("z-image-turbo")
    anchor = torch.ones(4, 2560)
    raw_tokens = torch.full_like(anchor, 1.5)
    assert torch.equal(turbo.raw_compatible_tokens(anchor, raw_tokens), torch.full_like(anchor, 2.0))
