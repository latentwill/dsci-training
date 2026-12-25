"""Weight-free adapter contracts and shared endpoint training mechanics."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping


def setting(config: Any, name: str, default: Any = None) -> Any:
    return config.get(name, default) if isinstance(config, Mapping) else getattr(config, name, default)


def torch_module():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Training requires PyTorch in the selected backend environment; run dsci-train setup --model MODEL."
        ) from exc
    return torch


@dataclass(frozen=True)
class AdapterSpec:
    model: str
    family: str
    variant: str
    model_id: str
    pipeline_class: str
    bank_dimensions: tuple[int, ...]
    conditioning_space: str
    native_format: str
    default_tokens: int
    default_lr: float
    schedule: str = "constant"
    time_distribution: str = "shifted_logit_normal"
    time_orientation: str = "noise_fraction"
    time_shift: float = 3.0
    init_scale: float = 0.02
    raw_gain_adjustment: float = 1.0
    context_limit: int = 512
    resolution_multiple: int = 16
    max_batch_size: int = 1
    supports_accumulation: bool = True
    qualification: str = "supported"

    def to_dict(self):
        return asdict(self)

    def bank_shape(self, count: int) -> tuple[int, ...]:
        if type(count) is not int or count < 1:
            raise ValueError("tokens must be a positive integer")
        return (count, *self.bank_dimensions)


@dataclass
class FrozenBatch:
    latents: Any
    context: Any
    mask: Any = None
    extras: dict[str, Any] = field(default_factory=dict)
    conditioning_space: str | None = None


@dataclass
class TrainingExample:
    noisy: Any
    time: Any
    target: Any
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class NativeCondition:
    context: Any
    mask: Any = None
    extras: dict[str, Any] = field(default_factory=dict)


class _OffloadInvocation:
    """Tensor-only invocation description used by ``BackwardSafeOffload``."""

    def __init__(self, module, args, kwargs, target):
        torch = torch_module()
        from torch.utils._pytree import tree_flatten, tree_unflatten

        leaves, spec = tree_flatten((args, kwargs))
        self.module = module
        self.target = torch.device(target)
        self.spec = spec
        self.tensor_positions = []
        self.tensor_values = []
        self.static_leaves = list(leaves)
        for index, value in enumerate(leaves):
            if isinstance(value, torch.Tensor):
                self.tensor_positions.append(index)
                self.tensor_values.append(value)
                self.static_leaves[index] = None
        self.output_spec = None
        self._tree_unflatten = tree_unflatten

    def call(self, tensors):
        leaves = list(self.static_leaves)
        for index, value in zip(self.tensor_positions, tensors):
            leaves[index] = value
        args, kwargs = self._tree_unflatten(leaves, self.spec)
        return self.module(*args, **kwargs)

    def reconstruct_output(self, outputs):
        if self.output_spec is None:
            raise RuntimeError("Offloaded block did not record its output structure")
        return self._tree_unflatten(outputs, self.output_spec)


class _BackwardSafeOffloadFunction:
    """Factory for a torch.autograd.Function without importing torch eagerly."""

    @staticmethod
    def make(torch):
        class Function(torch.autograd.Function):
            @staticmethod
            def forward(ctx, invocation, *tensor_inputs):
                target = invocation.target
                invocation.module.to(target)
                try:
                    with torch.no_grad():
                        result = invocation.call([value.to(target) for value in tensor_inputs])
                    from torch.utils._pytree import tree_flatten

                    output_leaves, output_spec = tree_flatten(result)
                    if not output_leaves or any(not isinstance(value, torch.Tensor) for value in output_leaves):
                        raise TypeError("Backward-safe offload only supports tensor module outputs")
                    invocation.output_spec = output_spec
                    ctx.invocation = invocation
                    ctx.input_requires_grad = tuple(value.requires_grad for value in tensor_inputs)
                    ctx.save_for_backward(*(value.detach().to("cpu") for value in tensor_inputs))
                    return tuple(output_leaves)
                finally:
                    invocation.module.to("cpu")

            @staticmethod
            def backward(ctx, *grad_outputs):
                invocation = ctx.invocation
                target = invocation.target
                saved = ctx.saved_tensors
                inputs = [
                    value.to(target).detach().requires_grad_(requires)
                    for value, requires in zip(saved, ctx.input_requires_grad)
                ]
                differentiable = [value for value in inputs if value.requires_grad]
                if not differentiable:
                    return (None, *([None] * len(inputs)))
                invocation.module.to(target)
                try:
                    with torch.enable_grad():
                        result = invocation.call(inputs)
                        from torch.utils._pytree import tree_flatten

                        output_leaves, _ = tree_flatten(result)
                        pairs = [
                            (output, grad)
                            for output, grad in zip(output_leaves, grad_outputs)
                            if isinstance(output, torch.Tensor) and output.requires_grad and grad is not None
                        ]
                        if pairs:
                            gradients = torch.autograd.grad(
                                [output for output, _ in pairs],
                                differentiable,
                                [grad for _, grad in pairs],
                                allow_unused=True,
                            )
                        else:
                            gradients = [None] * len(differentiable)
                    iterator = iter(gradients)
                    result_grads = [next(iterator) if requires else None for requires in ctx.input_requires_grad]
                    return (None, *result_grads)
                finally:
                    invocation.module.to("cpu")

        return Function


class BackwardSafeOffload:
    """Wrap a frozen block with CPU-weight, backward-safe recomputation."""

    def __new__(cls, module, target):
        torch = torch_module()

        class Wrapper(torch.nn.Module):
            def __init__(self, wrapped, execution_device):
                super().__init__()
                self.module = wrapped
                self.execution_device = torch.device(execution_device)
                self._function = _BackwardSafeOffloadFunction.make(torch)
                self._dsci_backward_safe_offload = True

            def __getattr__(self, name):
                try:
                    return super().__getattr__(name)
                except AttributeError:
                    wrapped = super().__getattr__("module")
                    return getattr(wrapped, name)

            def forward(self, *args, **kwargs):
                invocation = _OffloadInvocation(self.module, args, kwargs, self.execution_device)
                if not invocation.tensor_positions:
                    self.module.to(self.execution_device)
                    try:
                        with torch.no_grad():
                            return invocation.call([])
                    finally:
                        self.module.to("cpu")
                inputs = list(invocation.tensor_values)
                invocation.tensor_values = None
                outputs = self._function.apply(invocation, *inputs)
                if not isinstance(outputs, tuple):
                    outputs = (outputs,)
                return invocation.reconstruct_output(outputs)

        return Wrapper(module, target)


def install_backward_safe_offload(transformer, target):
    """Install wrappers around native transformer block lists."""
    torch = torch_module()
    names = {
        "transformer_blocks",
        "single_transformer_blocks",
        "blocks",
        "layers",
        "joint_blocks",
        "single_blocks",
        "double_blocks",
    }
    wrapped = []
    collections = []
    for qualified, candidate in list(transformer.named_modules()):
        if not isinstance(candidate, torch.nn.ModuleList) or qualified.rsplit(".", 1)[-1] not in names:
            continue
        collections.append(candidate)
    for collection in collections:
        for index, module in enumerate(list(collection)):
            if not isinstance(module, torch.nn.Module):
                continue
            if getattr(module, "_dsci_backward_safe_offload", False):
                wrapped.append(module)
                continue
            replacement = BackwardSafeOffload(module, target)
            collection[index] = replacement
            wrapped.append(replacement)
    return wrapped, collections


class TrainingAdapter:
    spec: AdapterSpec

    def __init__(self, config=None, *, pipeline=None, batches=None):
        self.config = config
        self.pipeline = pipeline
        self._batches = list(batches) if batches is not None else None
        self.identity = None
        self.anchor = None
        self.initial = None
        self._memory_profile = None
        self._memory_budget = 20 * 1024**3
        self._memory_stages = {}
        self._offload_blocks = []

    def validate_config(self, config):
        tokens = setting(config, "tokens", self.spec.default_tokens)
        self.spec.bank_shape(tokens)
        if tokens >= self.spec.context_limit:
            raise ValueError(f"tokens must leave prompt space below {self.spec.context_limit}")
        resolution = setting(config, "resolution", 512)
        if type(resolution) is not int or resolution < 64 or resolution % self.spec.resolution_multiple:
            raise ValueError(
                f"{self.spec.model} resolution must be >=64 and divisible by {self.spec.resolution_multiple}"
            )
        if setting(config, "batch_size", 1) != 1:
            raise ValueError(f"{self.spec.model} currently supports batch_size=1")
        if not self.spec.supports_accumulation and setting(config, "accumulation", 1) != 1:
            raise ValueError(f"{self.spec.model} currently supports accumulation=1")
        memory = setting(config, "memory", "auto")
        if memory not in {"auto", "standard", "low"}:
            raise ValueError("memory must be auto, standard, or low")
        if setting(config, "resume") and setting(config, "init_from"):
            raise ValueError("resume and init_from are mutually exclusive")

    def _validate_local_identity(self, path: Path):
        """Read optional model metadata without requiring manifests or file hashing."""
        for name in ("dsci-model.json", "kef-model.json"):
            manifest = path / name
            if manifest.is_file():
                record = json.loads(manifest.read_text(encoding="utf-8"))
                revision = setting(self.config, "revision") or record.get("revision", record.get("model_revision"))
                identity = {
                    "model": self.spec.model,
                    "model_id": record.get("model_id", record.get("model_repo", self.spec.model_id)),
                    "revision": revision,
                }
                for key in ("variant", "diffusers_revision"):
                    if key in record:
                        identity[key] = record[key]
                return identity
        return {
            "model": self.spec.model,
            "model_id": str(path),
            "revision": setting(self.config, "revision"),
        }

    @staticmethod
    def _is_offline(config) -> bool:
        return bool(setting(config, "offline", False) or os.environ.get("HF_HUB_OFFLINE") == "1")

    def load_frozen(self, config):
        torch_module()
        try:
            import diffusers
        except ImportError as exc:
            raise RuntimeError(
                f"Install the {self.spec.model} backend with dsci-train setup --model {self.spec.model}"
            ) from exc
        source = setting(config, "model_path") or self.spec.model_id
        path = Path(source).expanduser()
        offline = self._is_offline(config)
        if path.is_dir():
            self.identity = self._validate_local_identity(path)
            load_source = str(path)
            revision = None
        else:
            revision = setting(config, "revision") or None
            self.identity = {"model": self.spec.model, "model_id": str(source), "revision": revision}
            load_source = str(source)
        try:
            pipeline_class = getattr(diffusers, self.spec.pipeline_class)
        except AttributeError as exc:
            raise RuntimeError(
                f"This backend needs Diffusers with {self.spec.pipeline_class}; install the model-specific environment"
            ) from exc
        dtype = self.dtype(config)
        return pipeline_class.from_pretrained(
            load_source,
            revision=revision,
            torch_dtype=dtype,
            local_files_only=offline,
        )

    def dtype(self, config=None):
        torch = torch_module()
        name = setting(config or self.config, "precision", setting(config or self.config, "dtype", "bf16"))
        try:
            return {
                "bf16": torch.bfloat16,
                "fp16": torch.float16,
                "fp32": torch.float32,
                "bfloat16": torch.bfloat16,
                "float16": torch.float16,
                "float32": torch.float32,
            }[name]
        except KeyError as exc:
            raise ValueError("dtype must be bf16, fp16, or fp32") from exc

    def _effective_memory_profile(self, config=None):
        from ..config import effective_memory_mode

        return effective_memory_mode(config or self.config)

    def _compute_device(self, config=None):
        import torch

        return torch.device(setting(config or self.config, "device", "cuda"))

    def _pipeline_modules(self):
        if self.pipeline is None:
            return ()
        modules = []
        seen = set()
        for value in vars(self.pipeline).values():
            if hasattr(value, "parameters") and id(value) not in seen:
                seen.add(id(value))
                modules.append(value)
        return tuple(modules)

    @staticmethod
    def _move_module(module, device):
        if module is not None and hasattr(module, "to"):
            module.to(device)

    @staticmethod
    def _move_nonblock_weights(module, device):
        """Keep non-block transformer parameters resident for backward."""
        if getattr(module, "_dsci_backward_safe_offload", False):
            return
        module._apply(lambda value: value.to(device), recurse=False)
        for child in module.children():
            TrainingAdapter._move_nonblock_weights(child, device)

    def _configure_placement(self, config):
        self._memory_profile = self._effective_memory_profile(config)
        device = self._compute_device(config)
        transformer = getattr(self.pipeline, "transformer", None)
        if self._memory_profile == "standard":
            # Keep frozen encoders and VAE off GPU after pre-caching; only the transformer stays resident.
            for module in self._pipeline_modules():
                if module is transformer:
                    self._move_module(module, device)
                else:
                    self._move_module(module, "cpu")
            return
        for module in self._pipeline_modules():
            self._move_module(module, "cpu")
        if transformer is not None:
            self._offload_blocks, _ = install_backward_safe_offload(transformer, device)
            self._move_nonblock_weights(transformer, device)

    @contextmanager
    def stage_components(self, *names):
        """Stage named frozen components on the compute device, then return them to CPU."""
        modules = []
        seen = set()
        device = self._compute_device()
        transformer = getattr(self.pipeline, "transformer", None)
        for name in names:
            module = getattr(self.pipeline, name, None)
            if module is None or not hasattr(module, "to") or id(module) in seen:
                continue
            if self._memory_profile == "standard" and module is transformer:
                continue
            seen.add(id(module))
            modules.append(module)
        for module in modules:
            self._move_module(module, device)
        try:
            yield
        finally:
            for module in reversed(modules):
                self._move_module(module, "cpu")

    def _record_memory(self, stage):
        torch = torch_module()
        allocated = reserved = 0
        if torch.cuda.is_available() and self._compute_device().type == "cuda":
            device = self._compute_device()
            allocated = int(torch.cuda.max_memory_allocated(device))
            reserved = int(torch.cuda.max_memory_reserved(device))
        previous = self._memory_stages.get(stage, {})
        allocated = max(allocated, previous.get("peak_allocated_bytes", 0))
        reserved = max(reserved, previous.get("peak_reserved_bytes", 0))
        peak = max(allocated, reserved)
        self._memory_stages[stage] = {
            "peak_allocated_bytes": allocated,
            "peak_allocated_gib": allocated / 1024**3,
            "peak_reserved_bytes": reserved,
            "peak_reserved_gib": reserved / 1024**3,
            "peak_bytes": peak,
            "peak_gib": peak / 1024**3,
        }

    def memory_report(self, stage=None):
        """Return informational placement and observed peak-memory telemetry."""
        if stage is not None:
            self._record_memory(stage)
        profile = self._memory_profile or self._effective_memory_profile()
        peak_allocated = max((item["peak_allocated_bytes"] for item in self._memory_stages.values()), default=0)
        peak_reserved = max((item["peak_reserved_bytes"] for item in self._memory_stages.values()), default=0)
        peak = max(peak_allocated, peak_reserved)
        device = str(self._compute_device()) if self.config is not None else "unknown"
        budget = self._memory_budget if profile == "low" else None
        return {
            "profile": profile,
            "budget_bytes": budget,
            "budget_gib": budget / 1024**3 if budget is not None else None,
            "peak_allocated_bytes": peak_allocated,
            "peak_allocated_gib": peak_allocated / 1024**3,
            "peak_reserved_bytes": peak_reserved,
            "peak_reserved_gib": peak_reserved / 1024**3,
            "peak_bytes": peak,
            "peak_gib": peak / 1024**3,
            "within_budget": budget is None or peak <= budget,
            "stages": {name: dict(value) for name, value in self._memory_stages.items()},
            "placement": {
                "pipeline": "cpu",
                "preprocess": "sequential_component_offload",
                "transformer": "backward_safe_block_offload" if profile == "low" else device,
                "bank": device,
            },
            "gradient_checkpointing": bool(getattr(self, "_gradient_checkpointing", False)),
            "offload_blocks": len(self._offload_blocks),
        }

    def prepare(self, config):
        self.config = config
        self.validate_config(config)
        if self.pipeline is None:
            self.pipeline = self.load_frozen(config)
        self.validate_pipeline()
        self._memory_profile = self._effective_memory_profile(config)
        device = self._compute_device(config)
        # Keep every frozen module on CPU during pre-caching; encode_frozen stages components one at a time.
        for module in self._pipeline_modules():
            self._move_module(module, "cpu")
        for module in self._pipeline_modules():
            if hasattr(module, "requires_grad_"):
                module.eval().requires_grad_(False)
                for parameter in module.parameters():
                    parameter.grad = None
        transformer = self.pipeline.transformer
        self._gradient_checkpointing = bool(setting(config, "gradient_checkpointing", True))
        if self._gradient_checkpointing and hasattr(transformer, "enable_gradient_checkpointing"):
            transformer.enable_gradient_checkpointing()
        if self._batches is None:
            self._batches = self.prepare_dataset(config)
        if not self._batches:
            raise ValueError("Training dataset contains no training examples")
        self._record_memory("preprocess")
        torch = torch_module()
        if torch.cuda.is_available() and device.type == "cuda":
            torch.cuda.empty_cache()
        self._configure_placement(config)
        self._record_memory("prepared")
        return self

    def frozen_parameters(self):
        """Return every pipeline parameter exactly once, all non-trainable."""
        parameters = []
        seen = set()
        for module in self._pipeline_modules():
            for parameter in module.parameters():
                if id(parameter) not in seen:
                    seen.add(id(parameter))
                    parameters.append(parameter)
        return parameters

    def validate_pipeline(self):
        if not hasattr(self.pipeline, "transformer"):
            raise ValueError("Backend has no transformer")

    def prepare_dataset(self, config):
        """Consume the shared normalized data contract; only pre-injection data is cached."""
        from ..data import normalize_dataset

        records = normalize_dataset(
            setting(config, "data"),
            allow_empty_captions=setting(config, "allow_empty_captions", False),
            caption_mode=setting(config, "caption_mode", "paired"),
        )
        if hasattr(records, "records"):
            records = records.records
        batches = []
        for record in records:
            if setting(record, "split", "train") != "train":
                continue
            batch = self.encode_frozen(record)
            batch.latents = batch.latents.detach().cpu()
            batch.context = batch.context.detach().cpu()
            if batch.mask is not None:
                batch.mask = batch.mask.detach().cpu()
            batch.extras = {
                key: value.detach().cpu() if hasattr(value, "detach") else value
                for key, value in batch.extras.items()
            }
            batches.append(batch)
        return batches

    def encode_frozen(self, record):
        raise NotImplementedError(f"{self.spec.model} must implement native image/text encoding")

    def iter_batches(self, config=None):
        if not self._batches:
            raise RuntimeError("prepare(config) must precede iter_batches")
        torch = torch_module()
        seed = setting(config or self.config, "seed", 42)
        epoch = 0
        while True:
            order = torch.randperm(len(self._batches), generator=torch.Generator().manual_seed(seed + epoch)).tolist()
            for index in order:
                yield self._batches[index]
            epoch += 1

    def initialize_bank(self, config=None):
        torch = torch_module()
        config = config or self.config
        count = setting(config, "tokens", self.spec.default_tokens)
        generator = torch.Generator(device="cpu").manual_seed(setting(config, "seed", 42))
        values = torch.randn(self.spec.bank_shape(count), generator=generator, dtype=torch.float32) * self.spec.init_scale
        values = self.initialize_values(values)
        device = setting(config, "device", "cuda")
        values = values.to(device=device, dtype=torch.float32).contiguous()
        self.anchor = values.detach().clone()
        self.initial = values.detach().clone()
        bank = torch.nn.Parameter(values)
        initial_path = setting(config, "init_from")
        if initial_path:
            self.load_native(initial_path, bank)
        return bank

    def initialize_values(self, noise):
        return noise

    def state_dict(self):
        return {"anchor": self.anchor, "initial": self.initial, "identity": self.identity, "model": self.spec.model}

    def load_state_dict(self, state):
        torch = torch_module()
        if state.get("model") != self.spec.model or state.get("identity") != self.identity:
            raise ValueError("Adapter resume model/revision mismatch")
        for key in ("anchor", "initial"):
            value = state.get(key)
            expected = getattr(self, key)
            if value is None or expected is None or value.shape != expected.shape or not torch.isfinite(value).all():
                raise ValueError(f"Invalid adapter resume {key}")
            setattr(self, key, value.detach().to(expected).contiguous())

    def make_noisy_batch(self, latents, rng, recipe=None):
        torch = torch_module()
        random_device = getattr(rng, "device", latents.device)
        shape = (latents.shape[0],)
        if self.spec.time_distribution == "uniform":
            time = torch.rand(shape, generator=rng, device=random_device)
        else:
            time = torch.randn(shape, generator=rng, device=random_device).sigmoid()
            shift = self.spec.time_shift
            time = shift * time / (1 + (shift - 1) * time)
        time = time.to(latents.device).clamp(1e-4, 1 - 1e-4)
        noise = torch.randn(latents.shape, generator=rng, device=random_device, dtype=latents.dtype).to(latents.device)
        if self.spec.time_orientation == "clean_fraction":
            time = 1 - time
            target = latents - noise
            mix = time.to(latents.dtype).view(-1, *([1] * (latents.ndim - 1)))
            noisy = (1 - mix) * noise + mix * latents
        else:
            target = noise - latents
            mix = time.to(latents.dtype).view(-1, *([1] * (latents.ndim - 1)))
            noisy = (1 - mix) * latents + mix * noise
        return TrainingExample(noisy, time, target)

    def inject(self, context, bank, mask=None, *, strength=1.0, extras=None):
        torch = torch_module()
        if not math.isfinite(strength) or strength < 0:
            raise ValueError("strength must be finite and nonnegative")
        if tuple(context.shape[2:]) != self.spec.bank_dimensions:
            raise ValueError(f"Expected [B,S,{self.spec.bank_dimensions}] conditioning")
        if tuple(bank.shape[1:]) != self.spec.bank_dimensions:
            raise ValueError("Concept bank shape does not match selected model")
        if mask is not None and mask.shape != context.shape[:2]:
            raise ValueError("Mask must match conditioning batch and sequence dimensions")
        if strength == 0:
            return NativeCondition(context, mask, dict(extras or {}))
        if context.shape[1] + bank.shape[0] > self.spec.context_limit:
            raise ValueError("Caption plus concept bank exceeds context capacity; shorten the caption or reduce tokens")
        values = bank if self.anchor is None else self.anchor + strength * (bank - self.anchor)
        block = values.to(context).unsqueeze(0).expand(context.shape[0], *values.shape)
        result = torch.cat((context, block), dim=1)
        if mask is not None:
            mask = torch.cat(
                (mask, torch.ones(context.shape[0], bank.shape[0], device=mask.device, dtype=mask.dtype)), dim=1
            )
        return NativeCondition(result, mask, dict(extras or {}))

    def predict(self, example, condition):
        raise NotImplementedError

    def loss(self, batch, bank, *, generator):
        torch = torch_module()
        if isinstance(batch, Mapping):
            batch = FrozenBatch(**batch)
        if batch.conditioning_space and batch.conditioning_space != self.spec.conditioning_space:
            raise ValueError("Cached conditioning belongs to another injection boundary")
        device = bank.device
        dtype = self.dtype()
        batch = FrozenBatch(
            batch.latents.to(device=device, dtype=dtype),
            batch.context.to(device=device, dtype=dtype),
            batch.mask.to(device) if batch.mask is not None else None,
            {key: value.to(device) if hasattr(value, "to") else value for key, value in batch.extras.items()},
            batch.conditioning_space,
        )
        example = self.make_noisy_batch(batch.latents, generator)
        example.extras.update(batch.extras)
        condition = self.inject(batch.context, bank, batch.mask, extras=batch.extras)
        prediction = self.predict(example, condition)
        if prediction.shape != example.target.shape:
            raise ValueError("Native prediction and flow target shapes differ")
        self._record_memory("step")
        return torch.nn.functional.mse_loss(prediction.float(), example.target.float())

    def native_payload(self, bank, metadata=None):
        return {"tokens": bank, "anchor": self.anchor}, {}

    def endpoint_tokens(self, bank):
        return bank

    def export_native(self, bank, metadata, destination, *, overwrite=False):
        torch = torch_module()
        from ..artifacts import create_envelope, save_artifact

        if tuple(bank.shape[1:]) != self.spec.bank_dimensions or not torch.isfinite(bank).all():
            raise ValueError("Invalid shape or nonfinite concept bank")
        tensors, native = self.native_payload(bank, metadata)
        tensors = dict(tensors)
        if any(value is None or not torch.isfinite(value).all() for value in tensors.values()):
            raise ValueError("Export requires finite immutable anchor values")
        meta = {
            **dict(metadata),
            "schema_version": 1,
            "method": "append",
            "method_version": 1,
            "format": self.spec.native_format,
            "model": self.spec.model,
            "family": self.spec.family,
            "variant": self.spec.variant,
            "conditioning_space": self.spec.conditioning_space,
            "model_identity": self.identity,
            "num_tokens": bank.shape[0],
            "raw_gain_adjustment": self.spec.raw_gain_adjustment,
            "qualification": self.spec.qualification,
            "provenance": {**dict(metadata), "model_identity": self.identity},
            **native,
        }
        encoded = {key: value if isinstance(value, str) else json.dumps(value, sort_keys=True) for key, value in meta.items()}
        if "tokens" in tensors:
            tensor_key = "tokens"
        elif "residual" in tensors:
            tensor_key = "residual"
        elif "delta" in tensors:
            tensor_key = "delta"
        else:
            tensor_key = "anchor"
        envelope = create_envelope(
            self.spec.model,
            bank.shape[0],
            tensor_key=tensor_key,
            source_identities=self.identity or {},
            recipe={"adapter": self.spec.to_dict()},
            parents=tuple(metadata.get("parents", ())),
        )
        return save_artifact(
            destination,
            {key: value.detach().float().cpu().contiguous() for key, value in tensors.items()},
            envelope,
            native_metadata=encoded,
            overwrite=overwrite,
        )

    def decode_native(self, tensors):
        return tensors["tokens"], tensors["anchor"]

    def load_native(self, source, bank):
        torch = torch_module()
        from safetensors import safe_open

        with safe_open(str(source), framework="pt", device="cpu") as stream:
            metadata = stream.metadata() or {}
            if metadata.get("model") != self.spec.model:
                raise ValueError("Warm-start artifact model mismatch; transfer requires an explicit conversion")
            raw_format = metadata.get("format")
            if raw_format and raw_format != self.spec.native_format:
                canonical_actual = raw_format.replace("kef-", "dsci-").replace("kef.", "dsci.")
                canonical_expected = self.spec.native_format.replace("kef-", "dsci-").replace("kef.", "dsci.")
                if canonical_actual != canonical_expected:
                    raise ValueError("Warm-start artifact format mismatch; transfer requires an explicit conversion")
            if metadata.get("conditioning_space") and metadata.get("conditioning_space") != self.spec.conditioning_space:
                raise ValueError("Warm-start conditioning-space mismatch")
            raw_identity = metadata.get("model_identity")
            if self.identity is not None and raw_identity is not None:
                parsed_identity = json.loads(raw_identity)
                if parsed_identity is not None and parsed_identity != self.identity:
                    raise ValueError("Warm-start model revision mismatch")
            values, anchor = self.decode_native({key: stream.get_tensor(key) for key in stream.keys()})
        if values.shape != bank.shape or anchor.shape != bank.shape:
            raise ValueError("Warm-start token count/layout mismatch; refusing random fallback")
        if not torch.isfinite(values).all() or not torch.isfinite(anchor).all():
            raise ValueError("Nonfinite warm-start artifact")
        with torch.no_grad():
            bank.copy_(values.to(bank))
        self.anchor = anchor.to(bank).detach().contiguous()
        self.initial = bank.detach().clone()


def pack_latents(latents):
    if latents.ndim != 4 or latents.shape[-2] % 2 or latents.shape[-1] % 2:
        raise ValueError("Latents must be [B,C,H,W] with even H and W")
    batch, channels, height, width = latents.shape
    return (
        latents.reshape(batch, channels, height // 2, 2, width // 2, 2)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(batch, height * width // 4, channels * 4)
    )


def image_pixels(record, config):
    torch = torch_module()
    import numpy as np
    from PIL import Image, ImageOps

    path = setting(record, "image_path", setting(record, "image", setting(record, "path")))
    if path is None:
        raise ValueError("Dataset record is missing its image path")
    resolution = setting(config, "resolution", 512)
    with Image.open(path) as image:
        image = ImageOps.fit(
            ImageOps.exif_transpose(image).convert("RGB"),
            (resolution, resolution),
            method=Image.Resampling.LANCZOS,
        )
        return torch.from_numpy(np.array(image).copy()).permute(2, 0, 1).float().unsqueeze(0) / 127.5 - 1


def check_caption(tokenizer, caption, *, limit=512):
    """Refuse overlong inputs before calling a pipeline that might truncate."""
    if not isinstance(caption, str):
        raise ValueError("Dataset records require captions")
    text = caption
    if getattr(tokenizer, "chat_template", None):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": caption}], tokenize=False, add_generation_prompt=True
        )
    ids = tokenizer(text, truncation=False, return_tensors="pt")["input_ids"]
    if ids.shape[-1] >= limit:
        raise ValueError(f"Caption reaches the {limit}-token encoding limit; shorten it to avoid truncation")
