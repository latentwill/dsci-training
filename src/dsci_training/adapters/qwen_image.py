"""Qwen Image full-rank append route."""

from .base import (
    AdapterSpec,
    FrozenBatch,
    TrainingAdapter,
    check_caption,
    image_pixels,
    pack_latents,
    setting,
    torch_module,
)


class QwenImageAdapter(TrainingAdapter):
    spec = AdapterSpec(
        "qwen-image",
        "qwen-image",
        "base",
        "Qwen/Qwen-Image",
        "QwenImagePipeline",
        (3584,),
        "qwen2.5-vl-append",
        "dsci-guidance-v1",
        5,
        0.000185,
        schedule="one-cycle",
        time_distribution="uniform",
        init_scale=0.02,
        context_limit=4096,
    )

    def encode_frozen(self, record):
        torch = torch_module()
        device, dtype = setting(self.config, "device", "cuda"), self.dtype()
        pixels = image_pixels(record, self.config)
        caption = setting(record, "caption")
        if not isinstance(caption, str):
            raise ValueError("Qwen Image requires captions")
        check_caption(self.pipeline.tokenizer, caption)
        with torch.no_grad():
            with self.stage_components("vae"):
                encoded = (
                    self.pipeline.vae.encode(pixels.to(device=device, dtype=dtype).unsqueeze(2))
                    .latent_dist.sample()
                )
                config = self.pipeline.vae.config
                scale = getattr(config, "scaling_factor", None)
                if scale is not None:
                    encoded = encoded * scale
                else:
                    mean = torch.as_tensor(config.latents_mean, device=device, dtype=dtype).view(1, -1, 1, 1, 1)
                    std = torch.as_tensor(config.latents_std, device=device, dtype=dtype).view(1, -1, 1, 1, 1)
                    encoded = (encoded - mean) / std
            with self.stage_components("text_encoder", "text_encoder_2", "qwen"):
                context, mask = self.pipeline.encode_prompt(prompt=caption, device=device, max_sequence_length=512)
        return FrozenBatch(
            encoded[:, :, 0].detach(),
            context.detach(),
            mask,
            conditioning_space=self.spec.conditioning_space,
        )

    def make_noisy_batch(self, latents, rng, recipe=None):
        result = super().make_noisy_batch(latents, rng, recipe)
        height, width = latents.shape[-2:]
        result.noisy = pack_latents(result.noisy)
        result.target = pack_latents(result.target)
        result.extras["img_shapes"] = [(1, height // 2, width // 2)] * latents.shape[0]
        return result

    def predict(self, example, condition):
        return self.pipeline.transformer(
            hidden_states=example.noisy,
            timestep=example.time.to(example.noisy),
            encoder_hidden_states=condition.context,
            encoder_hidden_states_mask=condition.mask,
            img_shapes=example.extras["img_shapes"],
            return_dict=False,
        )[0]

    def native_payload(self, bank, metadata=None):
        return {"tokens": bank, "anchor": self.anchor}, {
            "schema_version": "1",
            "family": "qwen-image",
            "method": "append",
            "method_version": "1",
            "injection_space": "pre-text-normalization",
            "anchor_semantics": "reference",
            "hidden_dim": "3584",
        }

    def decode_native(self, tensors):
        tokens = tensors["tokens"] if "tokens" in tensors else tensors["concept_tokens"]
        anchor = tensors.get("anchor", tokens)
        return tokens, anchor
