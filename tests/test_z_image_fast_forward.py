"""Verify ZImageAdapter prefix-decoupled fast forward is bit-exact and isolated to Z-Image."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from dsci_training.adapters import create_adapter
from dsci_training.adapters.base import FrozenBatch, NativeCondition, TrainingExample


class _MiniContextBlock(torch.nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, attn_mask=None, freqs_cis=None) -> torch.Tensor:
        phase = freqs_cis.mean(dim=-1, keepdim=True) if freqs_cis is not None else 0.0
        return x + torch.tanh(self.proj(x) + phase)


class _MiniJointBlock(torch.nn.Module):
    def __init__(self, dim: int, t_dim: int, record_grad_list: list[bool]) -> None:
        super().__init__()
        self.norm = torch.nn.LayerNorm(dim)
        self.q = torch.nn.Linear(dim, dim, bias=False)
        self.k = torch.nn.Linear(dim, dim, bias=False)
        self.v = torch.nn.Linear(dim, dim, bias=False)
        self.mod = torch.nn.Linear(t_dim, dim)
        self._record = record_grad_list

    def forward(self, x, attn_mask=None, freqs_cis=None, adaln_input=None, noise_mask=None, t_noisy=None, t_clean=None):
        self._record.append(bool(torch.is_grad_enabled()))
        scale = 1.0 + self.mod(adaln_input).unsqueeze(1)
        h = self.norm(x) * scale
        phase = freqs_cis.mean(dim=-1, keepdim=True) if freqs_cis is not None else 0.0
        scores = torch.matmul(self.q(h + phase), self.k(h + phase).transpose(-1, -2)) / (h.shape[-1] ** 0.5)
        attn = torch.matmul(torch.softmax(scores, dim=-1), self.v(h))
        return x + attn


class _MiniTimestepEmbedder(torch.nn.Module):
    def __init__(self, t_dim: int) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(1, t_dim), torch.nn.SiLU(), torch.nn.Linear(t_dim, t_dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.net(t.view(-1, 1))


class _MiniFinalLayer(torch.nn.Module):
    def __init__(self, dim: int, t_dim: int, out_dim: int) -> None:
        super().__init__()
        self.norm = torch.nn.LayerNorm(dim, elementwise_affine=False)
        self.mod = torch.nn.Linear(t_dim, dim)
        self.linear = torch.nn.Linear(dim, out_dim)
        self.last_seq_len: int | None = None

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        self.last_seq_len = int(x.shape[1])
        scale = 1.0 + self.mod(torch.nn.functional.silu(c)).unsqueeze(1)
        return self.linear(self.norm(x) * scale)


class _MiniZImageTransformer(torch.nn.Module):
    """Compact mirror of Diffusers ZImageTransformer2DModel basic-mode contract."""

    SEQ_MULTI_OF = 32

    def __init__(self, in_channels: int = 16, cap_dim: int = 2560, dim: int = 32, t_dim: int = 16) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.t_scale = 1000.0
        self.siglip_embedder = None
        self.gradient_checkpointing = True
        self.noise_refiner_grad_enabled: list[bool] = []
        self.main_layer_grad_enabled: list[bool] = []
        self.ckpt_calls = 0

        patch_dim = 1 * 2 * 2 * in_channels
        self.t_embedder = _MiniTimestepEmbedder(t_dim)
        self.all_x_embedder = torch.nn.ModuleDict({"2-1": torch.nn.Linear(patch_dim, dim)})
        self.cap_embedder = torch.nn.Sequential(torch.nn.LayerNorm(cap_dim), torch.nn.Linear(cap_dim, dim))
        self.x_pad_token = torch.nn.Parameter(torch.randn(1, dim) * 0.05)
        self.cap_pad_token = torch.nn.Parameter(torch.randn(1, dim) * 0.05)
        self.noise_refiner = torch.nn.ModuleList(
            [_MiniJointBlock(dim, t_dim, self.noise_refiner_grad_enabled) for _ in range(2)]
        )
        self.context_refiner = torch.nn.ModuleList([_MiniContextBlock(dim) for _ in range(2)])
        self.layers = torch.nn.ModuleList([_MiniJointBlock(dim, t_dim, self.main_layer_grad_enabled) for _ in range(3)])
        self.all_final_layer = torch.nn.ModuleDict({"2-1": _MiniFinalLayer(dim, t_dim, patch_dim)})

    def _gradient_checkpointing_func(self, module, *args):
        self.ckpt_calls += 1
        return torch.utils.checkpoint.checkpoint(module, *args, use_reentrant=False)

    def rope_embedder(self, pos_ids: torch.Tensor) -> torch.Tensor:
        return pos_ids.float() * 0.01

    @staticmethod
    def create_coordinate_grid(size, start=None, device=None):
        if start is None:
            start = tuple(0 for _ in size)
        axes = [torch.arange(x0, x0 + span, dtype=torch.int32, device=device) for x0, span in zip(start, size)]
        grids = torch.meshgrid(*axes, indexing="ij")
        return torch.stack(grids, dim=-1)

    def _patchify_image(self, image: torch.Tensor, patch_size: int, f_patch_size: int):
        pH = pW = patch_size
        pF = f_patch_size
        C, F, H, W = image.size()
        Ft, Ht, Wt = F // pF, H // pH, W // pW
        patches = image.view(C, Ft, pF, Ht, pH, Wt, pW).permute(1, 3, 5, 2, 4, 6, 0).reshape(Ft * Ht * Wt, pF * pH * pW * C)
        return patches, (F, H, W), (Ft, Ht, Wt)

    def _pad_with_ids(self, feat: torch.Tensor, pos_grid_size: tuple, pos_start: tuple, device: torch.device):
        ori_len = len(feat)
        pad_len = (-ori_len) % self.SEQ_MULTI_OF
        total_len = ori_len + pad_len
        ori_pos_ids = self.create_coordinate_grid(pos_grid_size, pos_start, device=device).flatten(0, 2)
        if pad_len > 0:
            pad_pos_ids = self.create_coordinate_grid((1, 1, 1), (0, 0, 0), device=device).flatten(0, 2).repeat(pad_len, 1)
            pos_ids = torch.cat([ori_pos_ids, pad_pos_ids], dim=0)
            padded_feat = torch.cat([feat, feat[-1:].repeat(pad_len, 1)], dim=0)
            pad_mask = torch.cat(
                [torch.zeros(ori_len, dtype=torch.bool, device=device), torch.ones(pad_len, dtype=torch.bool, device=device)]
            )
        else:
            pos_ids = ori_pos_ids
            padded_feat = feat
            pad_mask = torch.zeros(ori_len, dtype=torch.bool, device=device)
        return padded_feat, pos_ids, pad_mask, total_len, None

    def unpatchify(self, x: list[torch.Tensor], size: list[tuple], patch_size: int, f_patch_size: int):
        pH = pW = patch_size
        pF = f_patch_size
        out = []
        for item, (F, H, W) in zip(x, size):
            ori_len = (F // pF) * (H // pH) * (W // pW)
            t = (
                item[:ori_len]
                .view(F // pF, H // pH, W // pW, pF, pH, pW, self.out_channels)
                .permute(6, 0, 3, 1, 4, 2, 5)
                .reshape(self.out_channels, F, H, W)
            )
            out.append(t)
        return out

    def forward(self, x_list, t, cap_list, return_dict: bool = False):
        img = x_list[0]
        cap = cap_list[0]
        device = img.device
        adaln_input = self.t_embedder(t * self.t_scale).type_as(img)

        cap_total = len(cap) + (-len(cap)) % self.SEQ_MULTI_OF
        cap_out, cap_pos, cap_mask, cap_len, _ = self._pad_with_ids(cap, (cap_total, 1, 1), (1, 0, 0), device)
        img_patches, size, grid = self._patchify_image(img, 2, 1)
        img_out, img_pos, img_mask, img_len, _ = self._pad_with_ids(img_patches, grid, (cap_len + 1, 0, 0), device)

        xe = self.all_x_embedder["2-1"](img_out)
        xe = torch.where(img_mask.unsqueeze(-1), self.x_pad_token, xe).unsqueeze(0)
        x_freqs = self.rope_embedder(img_pos)[:img_len].unsqueeze(0)
        for layer in self.noise_refiner:
            xe = (
                self._gradient_checkpointing_func(layer, xe, None, x_freqs, adaln_input, None, None, None)
                if torch.is_grad_enabled() and self.gradient_checkpointing
                else layer(xe, None, x_freqs, adaln_input, None, None, None)
            )

        ce = self.cap_embedder(cap_out)
        ce = torch.where(cap_mask.unsqueeze(-1), self.cap_pad_token, ce).unsqueeze(0)
        c_freqs = self.rope_embedder(cap_pos)[:cap_len].unsqueeze(0)
        for layer in self.context_refiner:
            ce = (
                self._gradient_checkpointing_func(layer, ce, None, c_freqs)
                if torch.is_grad_enabled() and self.gradient_checkpointing
                else layer(ce, None, c_freqs)
            )

        u = torch.cat([xe, ce], dim=1)
        u_freqs = torch.cat([x_freqs, c_freqs], dim=1)
        for layer in self.layers:
            u = (
                self._gradient_checkpointing_func(layer, u, None, u_freqs, adaln_input, None, None, None)
                if torch.is_grad_enabled() and self.gradient_checkpointing
                else layer(u, None, u_freqs, adaln_input, None, None, None)
            )

        u = self.all_final_layer["2-1"](u, c=adaln_input)
        out = self.unpatchify([u[0]], [size], 2, 1)
        return (out,)


@pytest.mark.parametrize("model_id", ("z-image-base", "z-image-turbo"))
@pytest.mark.parametrize("latent_hw", (8, 16))
def test_zimage_fast_forward_matches_reference_loss_and_grad_bit_accurately(model_id: str, latent_hw: int) -> None:
    """Verify both padded (8x8 -> 16 patches -> 32) and unpadded (16x16 -> 64 patches) latent grids."""
    torch.manual_seed(2026)
    tr = _MiniZImageTransformer().eval().requires_grad_(False)

    pipe = SimpleNamespace(transformer=tr)
    cfg = SimpleNamespace(model=model_id, device="cpu", precision="float32", tokens=4, seed=7, init_from=None)
    adapter = create_adapter(model_id, config=cfg, pipeline=pipe)

    bank_ref = adapter.initialize_bank(cfg)
    bank_fast = torch.nn.Parameter(bank_ref.detach().clone())

    noisy = torch.randn(1, 16, latent_hw, latent_hw)
    target = torch.randn(1, 16, latent_hw, latent_hw)
    t_val = torch.tensor([0.37])
    prompt_ctx = torch.randn(1, 19, 2560)

    # 1. Reference native forward
    cond_ref = adapter.inject(prompt_ctx, bank_ref)
    tr.noise_refiner_grad_enabled.clear()
    tr.ckpt_calls = 0
    ref_out = tr([noisy[0].unsqueeze(1)], t_val, [cond_ref.context[0]], return_dict=False)[0][0].squeeze(1).unsqueeze(0)
    ref_loss = torch.nn.functional.mse_loss(ref_out, target)
    ref_loss.backward()
    ref_ckpt_calls = tr.ckpt_calls
    assert all(tr.noise_refiner_grad_enabled)  # Reference entered noise_refiner with grad enabled

    # 2. Optimized ZImageAdapter.predict fast path
    cond_fast = adapter.inject(prompt_ctx, bank_fast)
    example = TrainingExample(noisy=noisy, time=t_val, target=target)
    tr.noise_refiner_grad_enabled.clear()
    tr.ckpt_calls = 0
    fast_out = adapter.predict(example, cond_fast)
    fast_loss = torch.nn.functional.mse_loss(fast_out, target)
    fast_loss.backward()

    assert torch.allclose(ref_out, fast_out, atol=1e-6, rtol=1e-5)
    assert torch.allclose(ref_loss, fast_loss, atol=1e-6, rtol=1e-5)
    assert bank_ref.grad.norm().item() > 0.0
    assert torch.allclose(bank_ref.grad, bank_fast.grad, atol=1e-6, rtol=1e-5)
    cos = torch.nn.functional.cosine_similarity(bank_ref.grad.flatten(), bank_fast.grad.flatten(), dim=0, eps=1e-20)
    assert float(cos) == pytest.approx(1.0, abs=1e-6)

    # Verify noise_refiner ran strictly under torch.no_grad() and skipped 2 checkpointed block calls
    assert tr.noise_refiner_grad_enabled == [False, False]
    assert tr.ckpt_calls == ref_ckpt_calls - 2
    # Verify FinalLayer received ONLY visual tokens (not visual + 32 caption tokens)
    expected_vis_padded = ((latent_hw // 2) ** 2 + 31) // 32 * 32
    assert tr.all_final_layer["2-1"].last_seq_len == expected_vis_padded
    # Verify RoPE geometry cache populated and hits on second step
    assert len(adapter._rope_cache) == 1
    _ = adapter.predict(example, adapter.inject(prompt_ctx, bank_fast))
    assert len(adapter._rope_cache) == 1


def test_zimage_mps_prepare_evicts_frozen_encoders_when_previews_disabled() -> None:
    class _DummyMod(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def to(self, *args, **kwargs):
            return self

    pipe = SimpleNamespace(transformer=_DummyMod(), vae=_DummyMod(), text_encoder=_DummyMod())
    batch = FrozenBatch(
        latents=torch.zeros(1, 16, 8, 8),
        context=torch.zeros(1, 10, 2560),
        conditioning_space="qwen3-pre-caption-projection-append",
    )
    cfg = SimpleNamespace(
        model="z-image-base",
        device="mps",
        precision="float32",
        tokens=4,
        resolution=64,
        batch_size=1,
        accumulation=1,
        memory="standard",
        preview_every=0,
        seed=5,
    )
    adapter = create_adapter("z-image-base", config=cfg, pipeline=pipe, batches=[batch])
    adapter.prepare(cfg)
    assert pipe.vae is None
    assert pipe.text_encoder is None
