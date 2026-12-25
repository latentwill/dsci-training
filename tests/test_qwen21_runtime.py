"""Runtime discovery, legacy marker compatibility, and standalone Qwen 2.1 checks."""

import json
from pathlib import Path

import pytest

from dsci_training import runtime
from dsci_training.adapters import create_adapter
from dsci_training.registry import get_model


def test_qwen21_setup_needs_no_external_backend_checkout(tmp_path: Path) -> None:
    model = get_model("qwen-image-2.1")
    plan = runtime.setup_plan(model, root=tmp_path)
    assert plan["backend"] == "qwen-image-2.1"
    assert any("-e" in cmd for cmd in plan["commands"])
    assert "kef_qwen21" not in plan["requirements"]


def test_find_runtime_accepts_legacy_marker_and_ignores_source_edits(tmp_path: Path) -> None:
    model = get_model("qwen-image-2.1")
    plan = runtime.setup_plan(model, root=tmp_path)
    destination = Path(plan["destination"])
    destination.mkdir(parents=True)
    executable = runtime._python(destination)
    executable.parent.mkdir(parents=True)
    executable.touch()
    (destination / "kef-runtime.json").write_text(json.dumps({"provenance": plan["provenance"]}))
    (destination.parent / "active.json").write_text(json.dumps({"directory": destination.name}))
    assert runtime.find_runtime(model, tmp_path) == destination


def test_qwen21_adapter_forward_loss_and_export(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from dsci_training.adapters.base import FrozenBatch

    seen: dict[str, object] = {}

    class _Transformer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(context_in_dim=4096, in_channels=64)
            self.proj = torch.nn.Linear(4096, 64, bias=False)

        def forward(
            self,
            *,
            hidden_states,
            encoder_hidden_states,
            encoder_hidden_states_mask,
            timestep,
            img_shapes,
            img_mask,
            kv_cache,
            kv_cache_mode,
            return_dict,
        ):
            seen["img_mask_shape"] = tuple(img_mask.shape)
            seen["img_shapes"] = img_shapes
            seen["mask_dtype"] = encoder_hidden_states_mask.dtype
            ctx = self.proj(encoder_hidden_states).mean(dim=1, keepdim=True)
            prefix = torch.zeros_like(hidden_states[:, :2])
            return (torch.cat([prefix, hidden_states + ctx], dim=1),)

    pipe = SimpleNamespace(transformer=_Transformer())
    batch = FrozenBatch(
        latents=torch.randn(1, 16, 64),
        context=torch.randn(1, 3, 4096),
        mask=torch.ones(1, 3, dtype=torch.bool),
        extras={"latent_height": 4, "latent_width": 4},
        conditioning_space="post_encoder_pre_txt_in",
    )
    adapter = create_adapter("qwen-image-2.1", pipeline=pipe, batches=[batch])
    config = SimpleNamespace(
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
    adapter.prepare(config)
    bank = adapter.initialize_bank(config)
    gen = torch.Generator(device="cpu").manual_seed(7)
    loss = adapter.loss(batch, bank, generator=gen)
    loss.backward()
    assert bank.grad is not None and torch.isfinite(bank.grad).all()
    assert seen["img_mask_shape"] == (1, 3 + 4 + 4)
    assert seen["img_shapes"] == [[(1, 4, 4)]]
    assert seen["mask_dtype"] is torch.bool

    out = adapter.export_native(bank, {"updates": 1}, tmp_path / "q21.safetensors")
    assert out.is_file()
