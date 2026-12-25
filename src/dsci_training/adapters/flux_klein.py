"""FLUX.2 Klein 9B append route with stacked Qwen3-8B layers 9, 18, and 27."""

from dataclasses import replace
import hashlib
import math

from .base import AdapterSpec, FrozenBatch, TrainingAdapter, TrainingExample, image_pixels, pack_latents, setting, torch_module


class FluxKleinAdapter(TrainingAdapter):
    spec = AdapterSpec(
        "flux-klein-9b-base",
        "flux-klein",
        "base-9b",
        "black-forest-labs/FLUX.2-klein-base-9B",
        "Flux2KleinPipeline",
        (12288,),
        "qwen3-8b-stacked-layers-9-18-27",
        "dsci-flux2-v1",
        16,
        0.003,
        init_scale=0.02,
        context_limit=4096,
    )
    backend_key = "klein-base-9b"
    inference_steps = 28

    def initialize_bank(self, config=None):
        torch = torch_module()
        bank = super().initialize_bank(config)
        if not setting(config or self.config, "init_from"):
            self.anchor = torch.zeros_like(bank).detach()
        return bank

    def validate_pipeline(self):
        super().validate_pipeline()
        config = self.pipeline.transformer.config
        if config.joint_attention_dim != 12288:
            raise ValueError("Klein 9B requires stacked Qwen3-8B layers 9/18/27 (12288 channels)")
        distilled = setting(self.pipeline.config, "is_distilled")
        if distilled is not None and bool(distilled) != self.spec.variant.startswith("distilled"):
            raise ValueError("Loaded Klein distilled/Base identity conflicts with selection")

    def encode_frozen(self, record):
        torch = torch_module()
        device, dtype = setting(self.config, "device", "cuda"), self.dtype()
        pipe = self.pipeline
        caption = setting(record, "caption")
        text = pipe.tokenizer.apply_chat_template(
            [{"role": "user", "content": caption}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        unpadded = pipe.tokenizer(text, return_tensors="pt", truncation=False)
        if unpadded.input_ids.shape[1] > 512:
            raise ValueError("Klein caption exceeds 512 tokens; no silent truncation")
        inputs = pipe.tokenizer(
            text, return_tensors="pt", padding="max_length", truncation=False, max_length=512
        ).to(device)
        pixels = image_pixels(record, self.config)
        image_hash = setting(record, "image_sha256", setting(record, "sha256"))
        if not image_hash:
            image_hash = hashlib.sha256(pixels.detach().cpu().float().numpy().tobytes()).hexdigest()
        generator = torch.Generator(device=device).manual_seed(int(image_hash[:16], 16) % (2**63 - 1))
        with torch.no_grad():
            with self.stage_components("text_encoder"):
                hidden = pipe.text_encoder(**inputs, output_hidden_states=True, use_cache=False).hidden_states
                context = torch.cat([hidden[index] for index in (9, 18, 27)], dim=-1).to(dtype)
                del hidden
            with self.stage_components("vae"):
                pixels = pixels.to(device=device, dtype=dtype)
                encoded = pipe.vae.encode(pixels).latent_dist.sample(generator=generator)
                packed = pack_latents(encoded)
                bn = pipe.vae.bn
                packed = (packed - bn.running_mean.to(packed)) / (bn.running_var + bn.eps).sqrt().to(packed)
                height, width = encoded.shape[-2] // 2, encoded.shape[-1] // 2
                image_ids = pipe._prepare_latent_ids(torch.zeros(1, packed.shape[-1], height, width)).to(device)
        return FrozenBatch(
            packed.detach(),
            context.detach(),
            extras={"img_ids": image_ids},
            conditioning_space=self.spec.conditioning_space,
        )

    def make_noisy_batch(self, latents, rng, recipe=None):
        torch = torch_module()
        sequence = latents.shape[1]
        m200 = 0.00016927 * sequence + 0.45666666
        m10 = 8.73809524e-05 * sequence + 1.89833333
        mu = m200 if sequence > 4300 else m200 + (self.inference_steps - 200) * (m200 - m10) / 190
        device = getattr(rng, "device", latents.device)
        time = torch.randn(latents.shape[0], generator=rng, device=device).sigmoid()
        shift = math.exp(mu)
        time = (shift * time / (1 + (shift - 1) * time)).to(latents.device).clamp(1e-4, 1 - 1e-4)
        noise = torch.randn(latents.shape, generator=rng, device=device, dtype=latents.dtype).to(latents.device)
        mix = time.to(latents.dtype).view(-1, 1, 1)
        return TrainingExample((1 - mix) * latents + mix * noise, time, noise - latents)

    def inject(self, context, bank, mask=None, *, strength=1.0, extras=None):
        torch = torch_module()
        condition = super().inject(context, bank, mask, strength=strength, extras=extras)
        ids = torch.zeros(
            condition.context.shape[0], condition.context.shape[1], 4, device=context.device, dtype=torch.float32
        )
        ids[..., 3] = torch.arange(condition.context.shape[1], device=context.device)
        condition.extras["txt_ids"] = ids
        return condition

    def predict(self, example, condition):
        return self.pipeline.transformer(
            hidden_states=example.noisy,
            timestep=example.time.to(example.noisy),
            guidance=None,
            encoder_hidden_states=condition.context,
            txt_ids=condition.extras["txt_ids"],
            img_ids=example.extras["img_ids"],
            return_dict=False,
        )[0]

    def native_payload(self, bank, metadata=None):
        return {"anchor": self.anchor, "residual": bank - self.anchor}, {
            "family": "flux2-klein-9b",
            "backend": self.backend_key,
            "injection_space": self.spec.conditioning_space,
            "stacked_dim": 12288,
            "allow_extrapolation": "true",
        }

    def decode_native(self, tensors):
        return tensors["anchor"] + tensors["residual"], tensors["anchor"]


class FluxKleinDistilledAdapter(FluxKleinAdapter):
    spec = replace(
        FluxKleinAdapter.spec,
        model="flux-klein-9b-distilled",
        variant="distilled-9b",
        model_id="black-forest-labs/FLUX.2-klein-9B",
        default_lr=0.001,
    )
    backend_key = "klein-9b"
    inference_steps = 4
