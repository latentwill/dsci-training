"""Standalone Qwen Image 2.1 adapter directly on ``QwenImage21Pipeline``."""

from __future__ import annotations

import json
from pathlib import Path

from .base import AdapterSpec, FrozenBatch, TrainingAdapter, TrainingExample, setting, torch_module


class Qwen21Adapter(TrainingAdapter):
    spec = AdapterSpec(
        "qwen-image-2.1",
        "qwen-image-2.1",
        "base",
        "Qwen/Qwen-Image-2.1",
        "QwenImage21Pipeline",
        (4096,),
        "post_encoder_pre_txt_in",
        "kef.qwen-image-2.1.dsci.v1",
        4,
        0.00075,
        schedule="constant",
        time_distribution="shifted_logit_normal",
        init_scale=0.02,
        context_limit=4096,
        resolution_multiple=32,
    )

    def validate_pipeline(self):
        super().validate_pipeline()
        config = self.pipeline.transformer.config
        if getattr(config, "context_in_dim", None) != 4096:
            raise ValueError("Qwen Image 2.1 requires transformer context_in_dim == 4096")
        if getattr(config, "in_channels", None) != 64:
            raise ValueError("Qwen Image 2.1 requires transformer in_channels == 64")

    def encode_frozen(self, record):
        torch = torch_module()
        import numpy as np
        from PIL import Image, ImageOps

        device = setting(self.config, "device", "cuda")
        dtype = self.dtype()
        resolution = setting(self.config, "resolution", 512)
        path = setting(record, "image_path", setting(record, "image", setting(record, "path")))
        if path is None:
            raise ValueError("Dataset record is missing its image path")
        caption = setting(record, "caption", "")
        if not isinstance(caption, str):
            raise ValueError("Qwen Image 2.1 captions must be strings")
        pipe = self.pipeline
        with torch.no_grad():
            with self.stage_components("vae"):
                with Image.open(Path(path)) as image:
                    fitted = ImageOps.fit(
                        ImageOps.exif_transpose(image).convert("RGBA"),
                        (resolution, resolution),
                        method=Image.Resampling.LANCZOS,
                    )
                    pixels = np.asarray(fitted).copy()
                vae_dtype = getattr(pipe.vae, "dtype", dtype)
                tensor = (
                    torch.from_numpy(pixels)
                    .permute(2, 0, 1)[None, :, None]
                    .to(device=device, dtype=vae_dtype)
                )
                latent = pipe._encode_vae_image(tensor / 127.5 - 1, generator=None)
                latent_height, latent_width = latent.shape[-2:]
                if latent_height % 2 or latent_width % 2:
                    raise ValueError("Qwen Image 2.1 latent grid axes must be even")
                packed = pipe._pack_latents(latent, 1, 64, latent_height, latent_width)
            with self.stage_components("text_encoder"):
                hidden, mask, slots = pipe.encode_prompt(prompt=caption, device=device)
                if slots is not None and bool(slots.any()):
                    raise ValueError("Text-to-image conditioning must contain no reference-image slots")
                if mask is None:
                    mask = torch.ones(hidden.shape[:2], device=hidden.device, dtype=torch.bool)
                mask = mask.bool()
        return FrozenBatch(
            packed.detach(),
            hidden.detach(),
            mask.detach(),
            {"latent_height": int(latent_height), "latent_width": int(latent_width)},
            self.spec.conditioning_space,
        )

    def make_noisy_batch(self, latents, rng, recipe=None):
        torch = torch_module()
        random_device = getattr(rng, "device", latents.device)
        image_tokens = latents.shape[1]
        mu = 0.5 + (image_tokens - 256) * (0.9 - 0.5) / (8192 - 256)
        time = torch.sigmoid(torch.randn((latents.shape[0],), generator=rng, device=random_device) + mu)
        time = time.to(latents.device).clamp(1e-5, 1 - 1e-5)
        noise = torch.randn(latents.shape, generator=rng, device=random_device, dtype=latents.dtype).to(latents.device)
        mix = time.to(latents.dtype).view(-1, 1, 1)
        return TrainingExample((1 - mix) * latents + mix * noise, time, noise - latents)

    def predict(self, example, condition):
        torch = torch_module()
        latent_height = int(example.extras["latent_height"])
        latent_width = int(example.extras["latent_width"])
        if latent_height % 2 or latent_width % 2:
            raise ValueError("Qwen Image 2.1 latent grid axes must be even")
        batch_size = condition.context.shape[0]
        device = condition.context.device
        img_mask = torch.cat(
            (
                torch.zeros(condition.context.shape[:2], device=device, dtype=torch.bool),
                torch.ones(batch_size, latent_height * latent_width // 4, device=device, dtype=torch.bool),
            ),
            dim=1,
        )
        output = self.pipeline.transformer(
            hidden_states=example.noisy,
            encoder_hidden_states=condition.context,
            encoder_hidden_states_mask=condition.mask,
            timestep=example.time.to(example.noisy),
            img_shapes=[[(1, latent_height, latent_width)]] * batch_size,
            img_mask=img_mask,
            kv_cache=None,
            kv_cache_mode=None,
            return_dict=False,
        )[0]
        return output[:, -example.noisy.shape[1] :]

    def native_payload(self, bank, metadata=None):
        model_id = self.identity.get("model_id") if isinstance(self.identity, dict) else None
        if model_id not in {"Qwen/Qwen-Image-2.1", "Comfy-Org/Qwen-Image-2.1"}:
            model_id = self.spec.model_id
        identity_payload: dict[str, object] = {
            "model_id": model_id,
            "hidden_dim": 4096,
            "boundary": "post_encoder_pre_txt_in",
            "route": "append_text_before_target_slots",
        }
        if isinstance(self.identity, dict) and self.identity.get("revision"):
            identity_payload["revision"] = self.identity["revision"]
        return {"tokens": bank, "anchor": self.anchor}, {
            "identity": json.dumps(identity_payload, sort_keys=True),
        }
