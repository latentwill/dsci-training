"""Krea 2 Raw: layerwise bank stays before frozen text fusion."""

from .base import (
    AdapterSpec,
    FrozenBatch,
    TrainingAdapter,
    TrainingExample,
    check_caption,
    image_pixels,
    setting,
    torch_module,
)


class Krea2Adapter(TrainingAdapter):
    spec = AdapterSpec(
        "krea2",
        "krea2",
        "raw",
        "krea/Krea-2-Raw",
        "Krea2Pipeline",
        (12, 2560),
        "layerwise-pre-fusion",
        "dsci-krea2-layerwise-v1",
        5,
        0.0003,
        init_scale=0.01,
        context_limit=4096,
    )

    def validate_pipeline(self):
        super().validate_pipeline()
        config = self.pipeline.transformer.config
        if config.num_text_layers != 12 or config.text_hidden_dim != 2560:
            raise ValueError("Krea Raw requires 12 text layers of width 2560")
        if setting(self.pipeline.config, "is_distilled", False):
            raise ValueError("Krea Turbo is an evaluation variant; select Krea Raw for training")

    def encode_frozen(self, record):
        torch = torch_module()
        device, dtype = setting(self.config, "device", "cuda"), self.dtype()
        pixels = image_pixels(record, self.config)
        caption = setting(record, "caption")
        check_caption(self.pipeline.tokenizer, caption)
        with torch.no_grad():
            with self.stage_components("vae"):
                pixels = pixels.to(device=device, dtype=dtype).unsqueeze(2)
                latents = self.pipeline.vae.encode(pixels).latent_dist.mode()
                config = self.pipeline.vae.config
                mean = torch.as_tensor(config.latents_mean, device=device, dtype=dtype).view(1, -1, 1, 1, 1)
                std = torch.as_tensor(config.latents_std, device=device, dtype=dtype).view(1, -1, 1, 1, 1)
                latents = (latents - mean) / std
                latent_height, latent_width = latents.shape[3] // 2, latents.shape[4] // 2
                packed = self.pipeline._pack_latents(
                    latents[:, :, 0],
                    batch_size=1,
                    num_channels_latents=latents.shape[1],
                    height=latents.shape[3],
                    width=latents.shape[4],
                )
            with self.stage_components("text_encoder", "text_encoder_2"):
                context, mask = self.pipeline.encode_prompt(caption, device=device, max_sequence_length=512)
        return FrozenBatch(
            packed.detach(),
            context.detach(),
            mask,
            {"latent_height": latent_height, "latent_width": latent_width},
            self.spec.conditioning_space,
        )

    def initialize_values(self, noise):
        torch = torch_module()
        if not self._batches:
            self._statistics_anchor = torch.zeros_like(noise)
            return noise
        values = torch.cat([batch.context.detach().float().cpu()[batch.mask.cpu().bool()] for batch in self._batches])
        if not values.shape[0]:
            self._statistics_anchor = torch.zeros_like(noise)
            return noise
        self._statistics_anchor = values.mean(0).expand(noise.shape).clone()
        return self._statistics_anchor + values.std(0, unbiased=False).clamp_min(1e-6) * noise

    def initialize_bank(self, config=None):
        bank = super().initialize_bank(config)
        if not setting(config or self.config, "init_from"):
            self.anchor = self._statistics_anchor.to(bank).detach().contiguous()
        return bank

    def make_noisy_batch(self, latents, rng, recipe=None):
        torch = torch_module()
        device = getattr(rng, "device", latents.device)
        shift = (1.15 - 0.5) / (6400 - 256) * (latents.shape[1] - 256) + 0.5
        time = (
            (torch.randn(latents.shape[0], generator=rng, device=device) + shift)
            .sigmoid()
            .to(latents.device)
            .clamp(1e-4, 1 - 1e-4)
        )
        noise = torch.randn(latents.shape, generator=rng, device=device, dtype=latents.dtype).to(latents.device)
        mix = time.to(latents.dtype).view(-1, 1, 1)
        return TrainingExample((1 - mix) * latents + mix * noise, time, noise - latents)

    def predict(self, example, condition):
        positions = self.pipeline.prepare_position_ids(
            condition.context.shape[1],
            example.extras["latent_height"],
            example.extras["latent_width"],
            example.noisy.device,
        )
        return self.pipeline.transformer(
            hidden_states=example.noisy,
            encoder_hidden_states=condition.context,
            timestep=example.time.to(example.noisy),
            position_ids=positions,
            encoder_attention_mask=condition.mask,
            return_dict=False,
        )[0]

    def native_payload(self, bank, metadata=None):
        return {"tokens": bank, "anchor": self.anchor}, {"num_text_layers": 12, "text_hidden_dim": 2560}
