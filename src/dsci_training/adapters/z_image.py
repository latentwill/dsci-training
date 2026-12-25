"""Separate append endpoint route for Z Image Base and Turbo."""

from dataclasses import replace
import json

from .base import AdapterSpec, FrozenBatch, TrainingAdapter, check_caption, image_pixels, setting, torch_module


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

    def predict(self, example, condition):
        torch = torch_module()
        output = self.pipeline.transformer(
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
