"""Cross-repo interop, example configs, CPU offload after caching, and legacy shims."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from dsci_training.adapters import create_adapter
from dsci_training.adapters.base import FrozenBatch
from dsci_training.config import resolve_config

ALL_MODELS = (
    "krea2",
    "qwen-image",
    "qwen-image-2.1",
    "z-image-base",
    "z-image-turbo",
    "anima",
    "flux-klein-9b-base",
    "flux-klein-9b-distilled",
)


def _find_dsci_guidance():
    try:
        import dsci_guidance

        return dsci_guidance
    except ImportError:
        for candidate in (
            Path(__file__).resolve().parents[2] / "dsci-comfyui",
            Path(__file__).resolve().parents[2] / "kef-comfyui",
        ):
            if (candidate / "dsci_guidance").is_dir():
                sys.path.insert(0, str(candidate))
                import dsci_guidance

                return dsci_guidance
    return None


@pytest.mark.parametrize("model_id", ALL_MODELS)
def test_example_configs_resolve_cleanly(model_id: str) -> None:
    path = Path(__file__).resolve().parents[1] / "examples" / f"{model_id}.yaml"
    assert path.is_file()
    config = resolve_config(config_path=path)
    assert config.model == model_id
    assert config.optimizer == "adamw"


@pytest.mark.parametrize("model_id", ALL_MODELS)
def test_adapter_exports_clean_safetensors_without_auxiliary_keys(tmp_path: Path, model_id: str) -> None:
    from safetensors import safe_open

    adapter = create_adapter(model_id)
    adapter.identity = {"model": model_id, "model_id": adapter.spec.model_id, "revision": "a" * 40}
    config = SimpleNamespace(
        model=model_id,
        device="cpu",
        precision="float32",
        tokens=adapter.spec.default_tokens,
        seed=11,
        init_from=None,
    )
    bank = adapter.initialize_bank(config)
    out = adapter.export_native(bank, {"updates": 100}, tmp_path / f"{model_id}.safetensors")

    with safe_open(str(out), framework="pt", device="cpu") as stream:
        keys = set(stream.keys())
        meta = stream.metadata() or {}
    assert not any(key.startswith(("kef_training.", "dsci_training.")) for key in keys)
    assert meta.get("method") == "append"

    guidance = _find_dsci_guidance()
    if guidance is not None:
        artifact = guidance.load_artifact(out)
        identity = guidance.ModelIdentity(artifact.family, None, "MockModel", artifact.family, "architecture-verified")
        stack = guidance.GuidanceStack((guidance.StackEntry(artifact=artifact, strength=1.0, slot=1),))
        plan = guidance.plan_guidance(identity, stack, text_cfg=3.5, negative_connected=True)
        assert plan.runtime if hasattr(plan, "runtime") else plan.report()["runtime"] == "ready"
        assert plan.gain == pytest.approx(3.5)


def test_standard_mode_keeps_non_transformer_modules_on_cpu_after_caching() -> None:
    moves: list[tuple[str, str]] = []

    class _TrackedModule(torch.nn.Module):
        def __init__(self, name: str) -> None:
            super().__init__()
            self.name = name
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def to(self, *args, **kwargs):
            device = args[0] if args else kwargs.get("device")
            moves.append((self.name, str(device)))
            return super().to(*args, **kwargs)

    class _Transformer(_TrackedModule):
        def __init__(self) -> None:
            super().__init__("transformer")
            self.config = SimpleNamespace(context_in_dim=4096, in_channels=64)

    pipe = SimpleNamespace(
        transformer=_Transformer(),
        vae=_TrackedModule("vae"),
        text_encoder=_TrackedModule("text_encoder"),
    )
    batch = FrozenBatch(
        latents=torch.randn(1, 16, 64),
        context=torch.randn(1, 3, 4096),
        mask=torch.ones(1, 3, dtype=torch.bool),
        extras={"latent_height": 4, "latent_width": 4},
        conditioning_space="post_encoder_pre_txt_in",
    )
    adapter = create_adapter("qwen-image-2.1", pipeline=pipe, batches=[batch])
    adapter.prepare(
        SimpleNamespace(
            model="qwen-image-2.1",
            device="cpu",
            precision="float32",
            tokens=4,
            resolution=64,
            batch_size=1,
            accumulation=1,
            memory="standard",
            seed=7,
        )
    )
    report = adapter.memory_report()
    assert report["placement"]["pipeline"] == "cpu"
    assert report["placement"]["preprocess"] == "sequential_component_offload"
    assert ("vae", "cpu") in moves
    assert ("text_encoder", "cpu") in moves


def test_legacy_kef_training_shims_import_cleanly() -> None:
    import kef_training
    from kef_training import artifacts, cli, config, data, engine, registry
    from kef_training.adapters import base, create_adapter as legacy_create_adapter

    assert kef_training.__version__ == "1.0.0"
    assert registry.get_model("krea2").lr == pytest.approx(0.0003)
    assert callable(cli.main)
    assert callable(config.resolve_config)
    assert callable(data.normalize_dataset)
    assert callable(engine.run_training)
    assert callable(artifacts.save_artifact)
    assert legacy_create_adapter is create_adapter
    assert hasattr(base, "TrainingAdapter")
