"""Anima native post-adapter append."""

import json
from pathlib import Path
from types import SimpleNamespace

from .base import AdapterSpec, FrozenBatch, TrainingAdapter, image_pixels, setting, torch_module


class AnimaAdapter(TrainingAdapter):
    spec = AdapterSpec(
        "anima",
        "anima",
        "base-v1.0",
        "circlestone-labs/Anima",
        "AnimaPipeline",
        (1024,),
        "anima-post-text-adapter",
        "dsci-anima-post-adapter-v1",
        16,
        0.0001,
        time_distribution="shifted_logit_normal",
        time_shift=3.0,
        init_scale=0.02,
        context_limit=4096,
    )

    def _validate_local_identity(self, path: Path):
        """Read optional converted-model metadata without enforcing manifest hashing."""
        for name in ("dsci-model.json", "kef-model.json"):
            manifest = path / name
            if manifest.is_file():
                record = json.loads(manifest.read_text(encoding="utf-8"))
                return {
                    "model": self.spec.model,
                    "model_id": record.get("model_repo", record.get("model_id", self.spec.model_id)),
                    "revision": setting(self.config, "revision") or record.get("model_revision", record.get("revision")),
                    "variant": record.get("variant", "base-v1.0"),
                    "diffusers_revision": record.get("diffusers_revision"),
                }
        return {
            "model": self.spec.model,
            "model_id": self.spec.model_id,
            "revision": setting(self.config, "revision"),
            "variant": "base-v1.0",
        }

    def load_frozen(self, config):
        try:
            from diffusers import AnimaTextConditioner, AutoencoderKLQwenImage, CosmosTransformer3DModel
            from transformers import AutoTokenizer, Qwen3Model, T5TokenizerFast
        except ImportError as exc:
            raise RuntimeError(
                "Anima requires its Diffusers and Transformers backend; run dsci-train setup --model anima"
            ) from exc
        dtype = self.dtype(config)
        offline = self._is_offline(config)
        model_path = setting(config, "model_path")
        if model_path:
            path = Path(model_path).expanduser()
            if path.is_dir():
                self.identity = self._validate_local_identity(path)
                root = str(path)
                revision = None
            else:
                root = str(model_path)
                revision = setting(config, "revision") or None
                self.identity = {
                    "model": self.spec.model,
                    "model_id": root,
                    "revision": revision,
                    "variant": "base-v1.0",
                }
        else:
            root = self.spec.model_id
            revision = setting(config, "revision") or None
            self.identity = {
                "model": self.spec.model,
                "model_id": root,
                "revision": revision,
                "variant": "base-v1.0",
            }
        is_local = Path(root).is_dir()

        def load(cls, part, *, with_dtype=True):
            kwargs = {"local_files_only": offline}
            if with_dtype:
                kwargs["torch_dtype"] = dtype
            if is_local:
                return cls.from_pretrained(str(Path(root) / part), **kwargs)
            return cls.from_pretrained(root, subfolder=part, revision=revision, **kwargs)

        return SimpleNamespace(
            vae=load(AutoencoderKLQwenImage, "vae"),
            text_encoder=load(Qwen3Model, "text_encoder"),
            text_conditioner=load(AnimaTextConditioner, "text_conditioner"),
            transformer=load(CosmosTransformer3DModel, "transformer"),
            tokenizer=load(AutoTokenizer, "tokenizer", with_dtype=False),
            t5_tokenizer=load(T5TokenizerFast, "t5_tokenizer", with_dtype=False),
        )

    def validate_pipeline(self):
        super().validate_pipeline()
        if (
            self.pipeline.text_conditioner.config.target_dim != 1024
            or self.pipeline.transformer.config.text_embed_dim != 1024
        ):
            raise ValueError("Anima requires 1024-wide post-adapter conditioning")

    def encode_frozen(self, record):
        torch = torch_module()
        device, dtype = setting(self.config, "device", "cuda"), self.dtype()
        pipe = self.pipeline
        caption = setting(record, "caption")
        qwen = pipe.tokenizer([caption], return_tensors="pt", padding=True)
        t5 = pipe.t5_tokenizer([caption], return_tensors="pt", padding=True)
        if max(qwen.input_ids.shape[1], t5.input_ids.shape[1]) > 512:
            raise ValueError("Anima caption exceeds 512 tokens; no silent truncation")
        qwen, t5 = qwen.to(device), t5.to(device)
        with torch.no_grad():
            with self.stage_components("text_encoder"):
                hidden = pipe.text_encoder(**qwen, output_hidden_states=False).last_hidden_state
                hidden = hidden * qwen.attention_mask.unsqueeze(-1).to(hidden)
            with self.stage_components("text_conditioner"):
                context = pipe.text_conditioner(
                    source_hidden_states=hidden,
                    target_input_ids=t5.input_ids,
                    target_attention_mask=t5.attention_mask,
                    source_attention_mask=qwen.attention_mask,
                )
            del hidden
            with self.stage_components("vae"):
                pixels = image_pixels(record, self.config).to(device=device, dtype=dtype).unsqueeze(2)
                latent = pipe.vae.encode(pixels).latent_dist.mode()
                mean = torch.as_tensor(pipe.vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
                std = torch.as_tensor(pipe.vae.config.latents_std, device=device).view(1, -1, 1, 1, 1)
                latent = ((latent.float() - mean) / std).to(dtype)
        return FrozenBatch(
            latent.detach(),
            context.detach(),
            extras={"valid_length": int(t5.attention_mask.sum())},
            conditioning_space=self.spec.conditioning_space,
        )

    def predict(self, example, condition):
        torch = torch_module()
        latent = example.noisy
        padding = torch.zeros(
            latent.shape[0], 1, latent.shape[-2] * 8, latent.shape[-1] * 8, device=latent.device, dtype=latent.dtype
        )
        return self.pipeline.transformer(
            hidden_states=latent,
            timestep=example.time.to(latent),
            encoder_hidden_states=condition.context,
            padding_mask=padding,
            return_dict=False,
        )[0]

    def native_payload(self, bank, metadata=None):
        return {"tokens": bank, "anchor": self.anchor}, {"route": "append"}
