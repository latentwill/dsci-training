"""One training lifecycle for all model families, with lazy ML dependencies."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import importlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import random
import sys
import time
from typing import Any, Mapping

from .checkpoints import CheckpointStore, RunLock, atomic_json, semantic_fingerprint
from .config import effective_memory_mode
from .optim import create_optimizer, optimizer_metrics, validate_bank, validate_optimizer
from .run_state import CancellationToken, RunRecord
from .schedules import ScheduleSpec, UpdateSchedule, _get
from .shared_loop import run_optimizer_loop


def _json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


def config_dict(config: Any) -> dict[str, Any]:
    if hasattr(config, "to_dict"):
        value = config.to_dict()
    elif is_dataclass(config):
        value = asdict(config)
    elif isinstance(config, Mapping):
        value = dict(config)
    else:
        value = vars(config)
    return _json_value(value)


def _make_adapter(config: Any) -> Any:
    module = importlib.import_module("dsci_training.adapters")
    factory = getattr(module, "create_adapter", None) or getattr(module, "get_adapter", None)
    if factory is None:
        raise RuntimeError("No model adapter factory is installed in this runtime")
    return factory(_get(config, "model"))


def _validate_common(config: Any) -> ScheduleSpec:
    validate_optimizer(config)
    spec = ScheduleSpec.from_config(config)
    for name, default in (("accumulation", 1), ("batch_size", 1), ("save_every", 250)):
        value = _get(config, name, default)
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    preview = _get(config, "preview_every", 0)
    if type(preview) is not int or preview < 0:
        raise ValueError("preview_every must be a nonnegative integer")
    maximum = _get(config, "max_grad_norm", 1.0)
    if not isinstance(maximum, (int, float)) or not math.isfinite(maximum) or maximum <= 0:
        raise ValueError("max_grad_norm must be positive and finite")
    seed = _get(config, "seed", 42)
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    memory = _get(config, "memory", "auto")
    if memory not in {"auto", "standard", "low"}:
        raise ValueError("memory must be one of: auto, standard, low")
    return spec


def _manifest(config: Any, *, validate_images: bool) -> Any:
    from .data import normalize_dataset

    return normalize_dataset(
        _get(config, "data"),
        allow_empty_captions=_get(config, "allow_empty_captions", False),
        caption_mode=_get(config, "caption_mode", "paired"),
        validate_images=validate_images,
    )


def dry_run(config: Any) -> dict[str, Any]:
    """Resolve contracts and data only; no torch, weights, output writes, or downloads."""
    spec = _validate_common(config)
    adapter = _make_adapter(config)
    if hasattr(adapter, "validate_config"):
        adapter.validate_config(config)
    manifest = _manifest(config, validate_images=False)
    indices = sorted(
        {
            0,
            spec.total_updates - 1,
            *([spec.warmup_steps - 1, spec.warmup_steps] if spec.warmup_steps else []),
        }
    )
    adapter_spec = getattr(adapter, "spec", None)
    return {
        "schema_version": 1,
        "status": "dry_run",
        "training_launched": False,
        "config": config_dict(config),
        "dataset": manifest.to_dict(),
        "schedule": asdict(spec),
        "lr_samples": [{"update": index, "lr": spec.lr_at(index)} for index in indices],
        "adapter": adapter_spec.to_dict() if hasattr(adapter_spec, "to_dict") else {"model": _get(config, "model")},
        "effective_batch_size": _get(config, "batch_size", 1) * _get(config, "accumulation", 1),
        "memory_profile": effective_memory_mode(config),
    }


def _parameters(bank: Any) -> tuple[list[str], list[Any]]:
    if isinstance(bank, Mapping):
        names = list(bank)
        if any(not isinstance(name, str) for name in names):
            raise ValueError("Bank parameter names must be strings")
        return names, [bank[name] for name in names]
    if hasattr(bank, "named_parameters"):
        pairs = list(bank.named_parameters())
        return [name for name, _ in pairs], [param for _, param in pairs]
    return ["bank"], [bank]


def _cpu_copy(value: Any) -> Any:
    if hasattr(value, "detach"):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_copy(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_cpu_copy(item) for item in value)
    return value


def _rng_state(torch: Any, training: Any, preview: Any) -> dict[str, Any]:
    state = {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
        "training": training.get_state(),
        "preview": preview.get_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    }
    if "numpy" in sys.modules:
        numpy = sys.modules["numpy"]
        name, values, position, gaussian, cached = numpy.random.get_state()
        state["numpy"] = [name, values.tolist(), position, gaussian, cached]
    return state


def _restore_rng(torch: Any, state: Mapping[str, Any], training: Any, preview: Any) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    training.set_state(state["training"].cpu())
    preview.set_state(state["preview"].cpu())
    if state.get("torch_cuda"):
        if not torch.cuda.is_available() or len(state["torch_cuda"]) != torch.cuda.device_count():
            raise ValueError("Resume requires the original CUDA RNG device topology")
        torch.cuda.set_rng_state_all([value.cpu() for value in state["torch_cuda"]])
    if "numpy" in state:
        numpy = importlib.import_module("numpy")
        name, values, position, gaussian, cached = state["numpy"]
        numpy.random.set_state((name, numpy.array(values, dtype="uint32"), position, gaussian, cached))


def _frozen_parameters(adapter: Any) -> list[Any]:
    if hasattr(adapter, "frozen_parameters"):
        return list(adapter.frozen_parameters())
    modules: list[Any] = []
    pipeline = getattr(adapter, "pipeline", None)
    if pipeline is not None:
        components = getattr(pipeline, "components", None)
        if isinstance(components, Mapping):
            modules.extend(components.values())
        modules.extend(vars(pipeline).values())
    model = getattr(adapter, "model", None)
    if model is not None:
        modules.append(model)
    parameters = {id(p): p for module in modules if hasattr(module, "parameters") for p in module.parameters()}
    return list(parameters.values())


def _batch_exposures(batch: Any, default: int) -> int:
    explicit = _get(batch, "image_exposures")
    if explicit is not None:
        if type(explicit) is not int or explicit < 1:
            raise ValueError("Batch image_exposures must be positive")
        return explicit
    latents = _get(batch, "latents")
    return int(latents.shape[0]) if latents is not None else default


def _runtime_record(torch: Any, adapter: Any) -> dict[str, Any]:
    versions = {}
    for package in ("dsci-training", "torch", "diffusers", "transformers", "bitsandbytes", "prodigyopt", "safetensors"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {
        "schema_version": 1,
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": versions,
        "cuda": torch.version.cuda,
        "model_identity": _json_value(getattr(adapter, "identity", None)),
    }


def _capture_memory(adapter: Any, config: Any, stage: str) -> dict[str, Any]:
    """Capture informational placement and peak-memory telemetry (no artificial kill-switch)."""
    report = adapter.memory_report(stage=stage)
    if not isinstance(report, Mapping):
        raise ValueError("Adapter memory_report() must return an object")
    normalized = _json_value(dict(report))
    if not isinstance(normalized, dict):
        raise ValueError("Adapter memory_report() returned a non-JSON report")
    return normalized


def _export_safetensors(adapter: Any, bank: Any, metadata: dict[str, Any], destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        return adapter.export_native(bank, metadata, destination, overwrite=True)
    except TypeError:
        if destination.exists():
            destination.unlink()
        return adapter.export_native(bank, metadata, destination)


def run_training(
    config: Any,
    *,
    resume: bool = False,
    adapter: Any = None,
    cancellation: CancellationToken | None = None,
) -> dict[str, Any]:
    """Execute a resolved training job, exporting ComfyUI-ready safetensors checkpoints."""
    spec = _validate_common(config)
    if resume and _get(config, "init_from"):
        raise ValueError("resume and init_from are mutually exclusive")
    supplied_adapter = adapter is not None
    adapter = adapter if supplied_adapter else _make_adapter(config)
    if hasattr(adapter, "validate_config"):
        adapter.validate_config(config)
    if _get(config, "preview_every", 0) and not callable(getattr(adapter, "preview", None)):
        raise ValueError("This adapter has no preview implementation; preview_every must be zero")
    manifest = getattr(adapter, "dataset_manifest", None) if supplied_adapter else _manifest(config, validate_images=True)
    values = config_dict(config)
    resolved_profile = effective_memory_mode(config)
    values["memory"] = resolved_profile
    fingerprint = semantic_fingerprint({**values, "dataset_fingerprint": manifest.fingerprint if manifest is not None else None})
    output_value = _get(config, "output")
    if not output_value:
        raise ValueError("A run output directory is required")
    output = Path(output_value).expanduser().resolve()
    try:
        torch = importlib.import_module("torch")
    except ImportError as exc:
        raise RuntimeError("Training requires PyTorch in the selected model runtime; run dsci-train setup first") from exc
    token = cancellation if cancellation is not None else CancellationToken()
    with RunLock(output), token:
        existing = [path for path in output.iterdir() if path.name != ".run.lock"]
        if existing and not resume:
            raise FileExistsError(f"Refusing to overwrite nonempty run directory: {output}; use resume or a new output")
        if resume:
            saved_path = output / "resolved-config.json"
            if not saved_path.is_file():
                raise FileNotFoundError(f"Resume requires {saved_path}")
            saved = json.loads(saved_path.read_text(encoding="utf-8"))
            if semantic_fingerprint(saved) != semantic_fingerprint(values):
                raise ValueError("Resume configuration changes the original experiment; create an explicit new run instead")
            if not (output / "run.json").is_file():
                raise FileNotFoundError("Resume requires the original run.json record")
            old_record = json.loads((output / "run.json").read_text(encoding="utf-8"))
            if old_record.get("fingerprint") != fingerprint:
                raise ValueError("Resume dataset content or configuration fingerprint differs from the original run")
        else:
            atomic_json(output / "resolved-config.json", values)
            if manifest is not None:
                manifest.write(output / "dataset-manifest.jsonl")
                atomic_json(output / "dataset.json", manifest.to_dict())
        record = RunRecord(output, resume=resume, config=values, fingerprint=fingerprint)
        updates = microbatches = exposures = 0
        last_checkpoint: str | None = None
        last_exported_step: int | None = None
        try:
            seed = _get(config, "seed", 42)
            random.seed(seed)
            torch.manual_seed(seed)
            if "numpy" in sys.modules:
                sys.modules["numpy"].random.seed(seed % (2**32))
            adapter.prepare(config)
            memory_evidence: dict[str, Any] = {
                "profile": resolved_profile,
                "prepared": _capture_memory(adapter, config, "prepared"),
                "latest_step": None,
            }
            record.update(memory=memory_evidence)
            bank = adapter.initialize_bank(config)
            names, parameters = _parameters(bank)
            validate_bank(parameters)
            frozen = _frozen_parameters(adapter)
            if any(parameter.requires_grad for parameter in frozen):
                raise ValueError("Adapter left model parameters trainable; only the FP32 bank may require gradients")
            if any(parameter.grad is not None for parameter in frozen):
                raise ValueError("Frozen model has unexpected existing gradients")
            optimizer = create_optimizer(parameters, config)
            schedule = UpdateSchedule(spec, optimizer)
            device = parameters[0].device
            rng_device = device if device.type == "cuda" else "cpu"
            training_rng = torch.Generator(device=rng_device).manual_seed(seed)
            preview_rng = torch.Generator(device=rng_device).manual_seed((seed + 1) % (2**63))
            precision = _get(config, "precision", "bfloat16")
            if precision not in {"bfloat16", "float16", "float32"}:
                raise ValueError(f"Unsupported precision: {precision}")
            scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and precision == "float16"))
            store = CheckpointStore(output)
            initial = {name: parameter.detach().cpu().clone() for name, parameter in zip(names, parameters)}
            batches = iter(adapter.iter_batches(config))
            if resume:
                state = store.load(fingerprint=fingerprint)
                saved_bank = state["bank"]
                if set(saved_bank) != set(names):
                    raise ValueError("Checkpoint bank parameter names differ from the selected adapter")
                with torch.no_grad():
                    for name, parameter in zip(names, parameters):
                        value = saved_bank[name]
                        if value.shape != parameter.shape or value.dtype != torch.float32 or not torch.isfinite(value).all().item():
                            raise ValueError(f"Checkpoint bank shape/dtype/finite mismatch: {name}")
                        parameter.copy_(value.to(parameter.device))
                initial = state["initial"]
                if set(initial) != set(names) or any(
                    initial[name].shape != parameter.shape
                    or initial[name].dtype != torch.float32
                    or not torch.isfinite(initial[name]).all().item()
                    for name, parameter in zip(names, parameters)
                ):
                    raise ValueError("Checkpoint immutable initialization is invalid")
                optimizer.load_state_dict(state["optimizer"])
                schedule.load_state_dict(state["schedule"])
                scaler.load_state_dict(state["scaler"])
                updates, microbatches, exposures = state["updates"], state["microbatches"], state["image_exposures"]
                if updates != schedule.next_update or microbatches != updates * _get(config, "accumulation", 1):
                    raise ValueError("Checkpoint is not at a consistent optimizer/accumulation boundary")
                if state.get("adapter") is not None:
                    if not hasattr(adapter, "load_state_dict"):
                        raise ValueError("Adapter cannot restore its saved state")
                    adapter.load_state_dict(state["adapter"])
                if getattr(adapter, "restores_data_cursor", False):
                    batches = iter(adapter.iter_batches(config))
                else:
                    for _ in range(microbatches):
                        try:
                            next(batches)
                        except StopIteration as exc:
                            raise ValueError("Adapter batch iterator cannot replay the checkpoint data cursor") from exc
                _restore_rng(torch, state["rng"], training_rng, preview_rng)
            runtime = _runtime_record(torch, adapter)
            atomic_json(output / ("source-runtime-resumed.json" if resume else "source-runtime.json"), runtime)
            metadata = {
                "schema_version": 1,
                "run_fingerprint": fingerprint,
                "config": values,
                "dataset_fingerprint": manifest.fingerprint if manifest is not None else None,
                "parent_artifact": values.get("init_from"),
                "source_runtime": runtime,
            }

            def checkpoint() -> str:
                nonlocal last_exported_step
                state = {
                    "schema_version": 1,
                    "updates": updates,
                    "microbatches": microbatches,
                    "image_exposures": exposures,
                    "bank": dict(zip(names, parameters)),
                    "initial": initial,
                    "optimizer": optimizer.state_dict(),
                    "schedule": schedule.state_dict(),
                    "scaler": scaler.state_dict(),
                    "rng": _rng_state(torch, training_rng, preview_rng),
                    "adapter": adapter.state_dict() if hasattr(adapter, "state_dict") else None,
                }
                path = store.save(_cpu_copy(state), step=updates, fingerprint=fingerprint)
                if updates > 0 and last_exported_step != updates:
                    _export_safetensors(
                        adapter,
                        bank,
                        {**metadata, "updates": updates, "artifact_role": "checkpoint"},
                        output / "checkpoints" / f"step-{updates:06d}.safetensors",
                    )
                    last_exported_step = updates
                record.update(
                    updates=updates,
                    microbatches=microbatches,
                    image_exposures=exposures,
                    last_checkpoint=str(path),
                )
                return str(path)

            if not resume:
                _export_safetensors(
                    adapter,
                    bank,
                    {**metadata, "updates": 0, "artifact_role": "initial"},
                    output / "initial.safetensors",
                )
                last_checkpoint = checkpoint()
            record.update(
                status="running",
                updates=updates,
                microbatches=microbatches,
                image_exposures=exposures,
                optimizer=asdict(optimizer.dsci_info),
                effective_batch_size=_get(config, "batch_size", 1) * _get(config, "accumulation", 1),
                unique_images=len(manifest.train_records) if manifest is not None else None,
            )
            started = time.monotonic()
            starting_exposures = exposures
            lr = 0.0

            def before_update(_step):
                nonlocal lr
                lr = schedule.apply()

            def next_batch():
                try:
                    return next(batches)
                except StopIteration as exc:
                    raise RuntimeError(
                        "Adapter iterator exhausted before the requested optimizer updates; "
                        "it must cycle data deterministically"
                    ) from exc

            def after_backward(batch):
                nonlocal microbatches, exposures
                microbatches += 1
                exposures += _batch_exposures(batch, _get(config, "batch_size", 1))

            def on_update(step, loss_value, grad_norm, _generator):
                nonlocal updates, last_checkpoint
                schedule.advance()
                updates = step
                step_memory = _capture_memory(adapter, config, "step")
                memory_evidence["latest_step"] = {"step": updates, "report": step_memory}
                record.update(memory=memory_evidence)
                elapsed = max(time.monotonic() - started, 1e-9)
                metric = {
                    "updates": updates,
                    "microbatches": microbatches,
                    "image_exposures": exposures,
                    "loss": loss_value,
                    "lr": lr,
                    "gradient_norm": grad_norm,
                    "images_per_second": (exposures - starting_exposures) / elapsed,
                    "memory": step_memory,
                    **optimizer_metrics(optimizer),
                }
                if device.type == "cuda":
                    metric["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                record.metric(metric)
                preview_every = _get(config, "preview_every", 0)
                if preview_every and updates % preview_every == 0 and not token.requested:
                    before_preview = _rng_state(torch, training_rng, preview_rng)
                    try:
                        adapter.preview(bank, updates, output / "previews", generator=preview_rng)
                    finally:
                        before_preview["preview"] = preview_rng.get_state()
                        _restore_rng(torch, before_preview, training_rng, preview_rng)
                if updates % _get(config, "save_every", 250) == 0:
                    last_checkpoint = checkpoint()

            run_optimizer_loop(
                steps=range(updates + 1, spec.total_updates + 1),
                accumulation=_get(config, "accumulation", 1),
                optimizer=optimizer,
                parameters=parameters,
                frozen_parameters=frozen,
                next_batch=next_batch,
                loss=lambda batch, generator: adapter.loss(batch, bank, generator=generator),
                generator=training_rng,
                scaler=scaler,
                max_grad_norm=_get(config, "max_grad_norm", 1.0),
                before_update=before_update,
                after_backward=after_backward,
                on_update=on_update,
                cancelled=lambda: token.requested,
            )
            last_checkpoint = checkpoint()
            cancelled = token.requested and updates < spec.total_updates
            if not cancelled:
                _export_safetensors(
                    adapter,
                    bank,
                    {**metadata, "updates": updates, "artifact_role": "final"},
                    output / "final.safetensors",
                )
            result = {
                "schema_version": 1,
                "status": "cancelled" if cancelled else "completed",
                "output": str(output),
                "updates": updates,
                "microbatches": microbatches,
                "image_exposures": exposures,
                "checkpoint": last_checkpoint,
                "signal": token.signal_number,
                "memory": memory_evidence,
            }
            record.update(**{key: value for key, value in result.items() if key != "schema_version"})
            return result
        except BaseException as exc:
            record.update(
                status="failed",
                error_type=type(exc).__name__,
                error=str(exc),
                attempted_updates=updates,
                attempted_microbatches=microbatches,
                attempted_image_exposures=exposures,
            )
            raise
