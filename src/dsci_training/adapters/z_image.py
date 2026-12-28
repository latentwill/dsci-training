"""Separate append endpoint route for Z Image Base and Turbo."""

from dataclasses import replace
import gc
import json

from .base import AdapterSpec, FrozenBatch, TrainingAdapter, check_caption, image_pixels, setting, torch_module

_ZIMAGE_SEQ_MULTI_OF = 32
_FAST_FORWARD_ATTRS = (
    "t_embedder",
    "t_scale",
    "all_x_embedder",
    "noise_refiner",
    "cap_embedder",
    "context_refiner",
    "layers",
    "all_final_layer",
    "rope_embedder",
    "x_pad_token",
    "cap_pad_token",
    "_patchify_image",
    "_pad_with_ids",
    "unpatchify",
)


class ZImageAdapter(TrainingAdapter):
    spec = AdapterSpec(
        "z-image-base",
        "z-image",
        "base",
        "Tongyi-MAI/Z-Image",
        "ZImagePipeline",
        (2560,),
        "qwen3-pre-caption-projection-append",
        "kef-zimage-research-v1",
        4,
        0.0001,
        time_orientation="clean_fraction",
        time_shift=6.0,
        init_scale=0.02,
        context_limit=4096,
        supports_accumulation=False,
    )

    def prepare(self, config):
        self._rope_cache = {}
        super().prepare(config)
        # On Apple Silicon unified memory (mps), moving frozen encoders/VAE to "cpu"
        # still occupies physical RAM. Release them once dataset pre-caching completes
        # unless live previews are requested.
        device = self._compute_device(config)
        if device.type == "mps" and not setting(config, "preview_every", 0) and self.pipeline is not None:
            for attr in ("vae", "text_encoder", "text_encoder_2"):
                if hasattr(self.pipeline, attr):
                    setattr(self.pipeline, attr, None)
            gc.collect()
            torch = torch_module()
            if getattr(torch, "mps", None) is not None and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
        return self

    def initialize_bank(self, config=None):
        torch = torch_module()
        endpoint = super().initialize_bank(config)
        return torch.nn.Parameter((endpoint.detach() - self.anchor).contiguous())

    def endpoint_tokens(self, bank):
        return self.anchor + bank

    def inject(self, context, bank, mask=None, *, strength=1.0, extras=None):
        return super().inject(context, self.endpoint_tokens(bank), mask, strength=strength, extras=extras)

    def encode_frozen(self, record):
        torch = torch_module()
        device, dtype = setting(self.config, "device", "cuda"), self.dtype()
        pixels = image_pixels(record, self.config)
        caption = setting(record, "caption")
        check_caption(self.pipeline.tokenizer, caption)
        with torch.no_grad():
            with self.stage_components("vae"):
                pixels = pixels.to(device=device, dtype=dtype)
                latent = self.pipeline.vae.encode(pixels).latent_dist.mode()
                latent = (latent - self.pipeline.vae.config.shift_factor) * self.pipeline.vae.config.scaling_factor
            with self.stage_components("text_encoder", "text_encoder_2"):
                contexts = self.pipeline._encode_prompt([caption], device=device, max_sequence_length=512)
        return FrozenBatch(
            latent.detach(),
            contexts[0].unsqueeze(0).detach(),
            conditioning_space=self.spec.conditioning_space,
        )

    @staticmethod
    def _supports_fast_forward(transformer) -> bool:
        if not all(hasattr(transformer, name) for name in _FAST_FORWARD_ATTRS):
            return False
        if getattr(transformer, "siglip_embedder", None) is not None:
            return False
        return "2-1" in getattr(transformer, "all_x_embedder", {}) and "2-1" in getattr(transformer, "all_final_layer", {})

    def _cached_bucket_geometry(self, tr, size, token_grid, x_ori_len: int, cap_ori_len: int, device, dtype):
        """Cache static 32-aligned RoPE tables and pad masks per (size, cap_ori_len, device)."""
        torch = torch_module()
        cache = getattr(self, "_rope_cache", None)
        if cache is None:
            cache = self._rope_cache = {}

        cap_total = cap_ori_len + (-cap_ori_len) % _ZIMAGE_SEQ_MULTI_OF
        key = (size, token_grid, x_ori_len, cap_ori_len, cap_total, str(device))
        cached = cache.get(key)
        if cached is not None:
            return cached

        with torch.no_grad():
            dummy_cap = torch.empty((cap_ori_len, 1), device=device, dtype=dtype)
            _, cap_pos_ids, cap_pad_mask, cap_len, _ = tr._pad_with_ids(
                dummy_cap, (cap_total, 1, 1), (1, 0, 0), device
            )
            dummy_img = torch.empty((x_ori_len, 1), device=device, dtype=dtype)
            _, x_pos_ids, x_pad_mask, x_total, _ = tr._pad_with_ids(
                dummy_img, token_grid, (cap_len + 1, 0, 0), device
            )
            cap_freqs = tr.rope_embedder(cap_pos_ids)[:cap_len].unsqueeze(0)
            x_freqs = tr.rope_embedder(x_pos_ids)[:x_total].unsqueeze(0)
            unified_freqs = torch.cat([x_freqs, cap_freqs], dim=1)
            entry = (
                x_total,
                cap_len,
                x_pad_mask.unsqueeze(-1),
                cap_pad_mask.unsqueeze(-1),
                x_freqs,
                cap_freqs,
                unified_freqs,
            )
            cache[key] = entry
            return entry

    def _predict_fast_single(self, tr, noisy_1, t_1, cap_1):
        """Numerically lossless Z-Image DSCI forward:
        - Runs t_embedder, patchify, all_x_embedder, and 2x noise_refiner under torch.no_grad()
          (zero trainable parameters upstream, skipping redundant checkpointing on noise_refiner).
        - Reuses cached 32-aligned coordinate/RoPE tables per shape bucket.
        - Slices visual tokens before all_final_layer so caption tokens skip final LayerNorm/Linear.
        """
        torch = torch_module()
        patch_size, f_patch_size = 2, 1
        patch_key = "2-1"
        device = noisy_1.device
        img_3d = noisy_1[0].unsqueeze(1)  # (C, F=1, H, W)
        cap_ori_len = int(cap_1.shape[0])

        with torch.no_grad():
            adaln_input = tr.t_embedder(t_1 * tr.t_scale).type_as(img_3d)
            img_patches, size, token_grid = tr._patchify_image(img_3d, patch_size, f_patch_size)
            x_ori_len = int(img_patches.shape[0])
            (
                x_total,
                cap_total,
                x_pad_mask,
                cap_pad_mask,
                x_freqs,
                cap_freqs,
                unified_freqs,
            ) = self._cached_bucket_geometry(tr, size, token_grid, x_ori_len, cap_ori_len, device, img_3d.dtype)

            x_pad_len = x_total - x_ori_len
            if x_pad_len > 0:
                img_patches = torch.cat([img_patches, img_patches[-1:].repeat(x_pad_len, 1)], dim=0)
            x = tr.all_x_embedder[patch_key](img_patches)
            x = torch.where(x_pad_mask, tr.x_pad_token, x).unsqueeze(0)
            for layer in tr.noise_refiner:
                x = layer(x, None, x_freqs, adaln_input, None, None, None)

        cap_pad_len = cap_total - cap_ori_len
        cap_padded = torch.cat([cap_1, cap_1[-1:].repeat(cap_pad_len, 1)], dim=0) if cap_pad_len > 0 else cap_1
        cap_emb = tr.cap_embedder(cap_padded)
        cap_emb = torch.where(cap_pad_mask, tr.cap_pad_token, cap_emb).unsqueeze(0)

        use_ckpt = torch.is_grad_enabled() and bool(getattr(tr, "gradient_checkpointing", False)) and hasattr(
            tr, "_gradient_checkpointing_func"
        )
        for layer in tr.context_refiner:
            cap_emb = tr._gradient_checkpointing_func(layer, cap_emb, None, cap_freqs) if use_ckpt else layer(
                cap_emb, None, cap_freqs
            )

        unified = torch.cat([x, cap_emb], dim=1)
        for layer in tr.layers:
            unified = (
                tr._gradient_checkpointing_func(layer, unified, None, unified_freqs, adaln_input, None, None, None)
                if use_ckpt
                else layer(unified, None, unified_freqs, adaln_input, None, None, None)
            )

        vis_out = tr.all_final_layer[patch_key](unified[:, :x_total], c=adaln_input)
        unpatched = tr.unpatchify([vis_out[0]], [size], patch_size, f_patch_size)
        return unpatched[0].squeeze(1).unsqueeze(0)

    def predict(self, example, condition):
        torch = torch_module()
        tr = self.pipeline.transformer
        if example.noisy.shape[0] == 1 and self._supports_fast_forward(tr):
            return self._predict_fast_single(
                tr,
                example.noisy,
                example.time.to(example.noisy),
                condition.context[0],
            )
        output = tr(
            list(example.noisy.unsqueeze(2).unbind(0)),
            example.time.to(example.noisy),
            list(condition.context.unbind(0)),
            return_dict=False,
        )[0]
        if not isinstance(output, list) or len(output) != example.noisy.shape[0]:
            raise ValueError("Z Image native forward must return one latent per example")
        return torch.stack(output).squeeze(2)

    def native_payload(self, bank, metadata=None):
        route = {
            "mode": "append",
            "num_tokens": bank.shape[0],
            "trigger": "concept",
            "initializer": "style",
            "carrier_template": "{caption}",
            "carrier_mode": "separate",
            "depth_layers": [0, 10, 20],
            "direction_only": False,
            "initialization": "random",
            "init_noise_scale": self.spec.init_scale,
        }
        nested: dict[str, object] = {
            "model": self.spec.model,
            "model_identity": self.identity,
            "raw_gain_adjustment": self.spec.raw_gain_adjustment,
            "allow_extrapolation": True,
        }
        if isinstance(self.identity, dict):
            if self.identity.get("model_id"):
                nested["model_id"] = self.identity["model_id"]
            if self.identity.get("revision"):
                nested["model_revision"] = self.identity["revision"]
        if isinstance(metadata, dict) and type(metadata.get("updates")) is int:
            nested["step"] = metadata["updates"]
        return {"anchor": self.anchor.unsqueeze(0), "delta": bank.unsqueeze(0)}, {
            "route": json.dumps(route),
            "metadata": json.dumps(nested),
        }

    def decode_native(self, tensors):
        anchor = tensors["anchor"]
        delta = tensors["delta"]
        if anchor.ndim != 3 or anchor.shape[0] != 1 or delta.shape != anchor.shape:
            raise ValueError("Z Image requires one separate append anchor/delta bank")
        return (anchor + delta)[0], anchor[0]


class ZImageTurboAdapter(ZImageAdapter):
    spec = replace(
        ZImageAdapter.spec,
        model="z-image-turbo",
        variant="turbo",
        model_id="Tongyi-MAI/Z-Image-Turbo",
        default_lr=0.00015,
        time_shift=3.0,
        raw_gain_adjustment=2.0,
    )

    def raw_compatible_tokens(self, anchor, raw_tokens):
        """Explicit Base/RAW transfer: gain acts on the learned residual."""
        torch = torch_module()
        if anchor.shape != raw_tokens.shape or tuple(anchor.shape[1:]) != self.spec.bank_dimensions:
            raise ValueError("RAW anchor/token layout mismatch")
        if not torch.isfinite(anchor).all() or not torch.isfinite(raw_tokens).all():
            raise ValueError("RAW compatibility requires finite tensors")
        return anchor + self.spec.raw_gain_adjustment * (raw_tokens - anchor)
