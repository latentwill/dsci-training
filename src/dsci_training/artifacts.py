"""Non-executable inference artifacts with explicit family/variant identity.

The namespaced envelope augments native safetensors metadata and tensor names
without adding extraneous tensors to the file.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile
from typing import Any, Mapping

ARTIFACT_SCHEMA_VERSION = 1
ENVELOPE_KEY = "dsci_training.envelope"
LEGACY_ENVELOPE_KEY = "kef_training.envelope"
MAX_HEADER_BYTES = 16 * 1024 * 1024
_DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "F8_E4M3FN": 1, "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8,
}


class ArtifactError(ValueError):
    """Artifact identity, shape, metadata, or safe serialization is invalid."""


def _canonical(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ArtifactError(f"Artifact metadata must be finite JSON data: {exc}") from exc


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ArtifactError(f"Duplicate artifact JSON key {key!r}")
        result[key] = value
    return result


def _parse_json(value: str | bytes) -> Any:
    def invalid_constant(value: str) -> None:
        raise ArtifactError(f"Non-finite JSON metadata value {value}")

    try:
        return json.loads(value, object_pairs_hook=_object, parse_constant=invalid_constant)
    except (ValueError, UnicodeError) as exc:
        raise ArtifactError(f"Invalid artifact JSON: {exc}") from exc


def _shape(value: Any, label: str, *, allow_zero: bool = False) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or any(
        type(size) is not int or size < (0 if allow_zero else 1) for size in value
    ):
        raise ArtifactError(f"{label}: expected an integer tensor shape")
    return tuple(value)


def _matches_bank_shape(actual: tuple[int, ...], expected: tuple[int, ...]) -> bool:
    if actual == expected:
        return True
    # Z Image research format stores a singleton leading batch axis: (1, N, 2560).
    return len(actual) == len(expected) + 1 and actual[0] == 1 and actual[1:] == expected


@dataclass(frozen=True)
class ArtifactEnvelope:
    model_id: str
    family: str
    variant: str
    conditioning_space: str
    layout: str
    bank_shape: tuple[int, ...]
    tensor_key: str = "tokens"
    source_identities: Mapping[str, Any] = field(default_factory=dict)
    recipe: Mapping[str, Any] = field(default_factory=dict)
    dataset_sha256: str | None = None
    run_sha256: str | None = None
    parents: tuple[Mapping[str, Any], ...] = ()
    tensor_shapes: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    schema_version: int = ARTIFACT_SCHEMA_VERSION
    artifact_type: str = "inference"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ArtifactEnvelope:
        if not isinstance(value, dict):
            raise ArtifactError("Artifact envelope must be an object")
        try:
            fields_map = dict(value)
            fields_map["bank_shape"] = _shape(fields_map["bank_shape"], "bank_shape")
            shapes = fields_map.get("tensor_shapes", {})
            if not isinstance(shapes, dict):
                raise ArtifactError("tensor_shapes must be an object")
            fields_map["tensor_shapes"] = {
                key: _shape(shape, key, allow_zero=True) for key, shape in shapes.items()
            }
            parents = fields_map.get("parents", [])
            if not isinstance(parents, (list, tuple)) or any(not isinstance(parent, dict) for parent in parents):
                raise ArtifactError("parents must be a list of lineage objects")
            fields_map["parents"] = tuple(parents)
            envelope = cls(**fields_map)
        except (KeyError, TypeError) as exc:
            raise ArtifactError(f"Incomplete or unknown artifact envelope fields: {exc}") from exc
        validate_envelope(envelope)
        return envelope


def create_envelope(model_id: str, token_count: int, *, tensor_key: str = "tokens", **metadata: Any) -> ArtifactEnvelope:
    from .registry import get_model

    spec = get_model(model_id)
    if type(token_count) is not int or token_count <= 0:
        raise ArtifactError("token_count must be a positive integer")
    envelope = ArtifactEnvelope(
        model_id=spec.id,
        family=spec.family,
        variant=spec.variant,
        conditioning_space=spec.injection,
        layout="tokens,layers,channels" if len(spec.bank_shape) == 2 else "tokens,channels",
        bank_shape=(token_count, *spec.bank_shape),
        tensor_key=tensor_key,
        **metadata,
    )
    validate_envelope(envelope)
    return envelope


def validate_envelope(
    envelope: ArtifactEnvelope,
    *,
    expected_model: str | None = None,
    expected_shape: tuple[int, ...] | None = None,
) -> None:
    from .registry import get_model

    if type(envelope.schema_version) is not int or envelope.schema_version != ARTIFACT_SCHEMA_VERSION:
        raise ArtifactError(f"Unsupported artifact schema {envelope.schema_version!r}")
    if envelope.artifact_type != "inference":
        raise ArtifactError("Expected an inference artifact, not resumable training state")
    try:
        spec = get_model(envelope.model_id)
    except ValueError as exc:
        raise ArtifactError(str(exc)) from exc
    if spec.id != envelope.model_id:
        raise ArtifactError("Artifact identity must use the canonical model ID, not an alias")
    if envelope.family != spec.family or envelope.variant != spec.variant:
        raise ArtifactError("Artifact model ID, family, and variant disagree")
    if envelope.conditioning_space != spec.injection:
        raise ArtifactError("Artifact conditioning space does not match this model's injection boundary")
    layout = "tokens,layers,channels" if len(spec.bank_shape) == 2 else "tokens,channels"
    if envelope.layout != layout:
        raise ArtifactError(f"Artifact layout must be {layout!r}")
    bank_shape = _shape(envelope.bank_shape, "bank_shape")
    if len(bank_shape) != 1 + len(spec.bank_shape) or bank_shape[1:] != spec.bank_shape:
        raise ArtifactError(f"Artifact shape {bank_shape} is incompatible with {spec.id}: expected (N, {spec.bank_shape})")
    if not isinstance(envelope.tensor_key, str) or not envelope.tensor_key or envelope.tensor_key == "__metadata__":
        raise ArtifactError("Artifact tensor_key must name a tensor")
    if expected_model is not None and get_model(expected_model).id != spec.id:
        raise ArtifactError(f"Wrong artifact model/variant: {spec.id}; expected {get_model(expected_model).id}")
    if expected_shape is not None and bank_shape != _shape(expected_shape, "expected_shape"):
        raise ArtifactError(f"Warm-start shape mismatch: artifact {bank_shape}; expected {tuple(expected_shape)}")
    for key in ("source_identities", "recipe", "tensor_shapes"):
        if not isinstance(getattr(envelope, key), Mapping):
            raise ArtifactError(f"{key} must be a metadata mapping")
    if not isinstance(envelope.parents, (list, tuple)) or any(not isinstance(parent, Mapping) for parent in envelope.parents):
        raise ArtifactError("parents must contain lineage metadata mappings")
    for name in ("dataset_sha256", "run_sha256"):
        digest = getattr(envelope, name)
        if digest is not None and (not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)):
            raise ArtifactError(f"{name} must be a lowercase SHA-256 digest")
    for key, shape in envelope.tensor_shapes.items():
        if not isinstance(key, str) or not key or key == "__metadata__":
            raise ArtifactError("Invalid tensor name in tensor_shapes")
        _shape(shape, f"tensor_shapes.{key}", allow_zero=True)
    _canonical(envelope.to_dict())


def validate_artifact(
    tensors: Mapping[str, Any],
    envelope: ArtifactEnvelope,
    *,
    expected_model: str | None = None,
    expected_shape: tuple[int, ...] | None = None,
) -> None:
    validate_envelope(envelope, expected_model=expected_model, expected_shape=expected_shape)
    if not isinstance(tensors, Mapping) or not tensors:
        raise ArtifactError("Artifact must contain tensors")
    shapes: dict[str, tuple[int, ...]] = {}
    for key, tensor in tensors.items():
        if not isinstance(key, str) or not key or key == "__metadata__":
            raise ArtifactError(f"Invalid native tensor name {key!r}")
        shape = tensor.get("shape") if isinstance(tensor, Mapping) else getattr(tensor, "shape", None)
        shapes[key] = _shape(tuple(shape) if shape is not None else None, key, allow_zero=True)
    if envelope.tensor_key not in shapes:
        raise ArtifactError(f"Artifact is missing its endpoint bank tensor {envelope.tensor_key!r}")
    if not _matches_bank_shape(shapes[envelope.tensor_key], tuple(envelope.bank_shape)):
        raise ArtifactError(f"Bank tensor shape {shapes[envelope.tensor_key]} differs from declared {envelope.bank_shape}")
    if envelope.tensor_shapes and shapes != {key: tuple(value) for key, value in envelope.tensor_shapes.items()}:
        raise ArtifactError("Native tensor names or shapes differ from the artifact envelope")


def read_artifact_header(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if path.suffix.lower() != ".safetensors":
        raise ArtifactError("Only .safetensors artifacts are accepted; pickle/.pt/.bin imports are not executed")
    try:
        with path.open("rb") as stream:
            file_size = os.fstat(stream.fileno()).st_size
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise ArtifactError("Truncated safetensors header")
            length = struct.unpack("<Q", prefix)[0]
            if length < 2 or length > MAX_HEADER_BYTES or length > file_size - 8:
                raise ArtifactError("Invalid or excessive safetensors header length")
            header = _parse_json(stream.read(length))
    except OSError as exc:
        raise ArtifactError(f"Cannot read artifact {path}: {exc}") from exc
    if not isinstance(header, dict):
        raise ArtifactError("Safetensors header must be a JSON object")
    metadata = header.get("__metadata__", {})
    if not isinstance(metadata, dict) or any(not isinstance(value, str) for value in metadata.values()):
        raise ArtifactError("Safetensors metadata must contain string values")
    ranges: list[tuple[int, int]] = []
    for key, descriptor in header.items():
        if key == "__metadata__":
            continue
        if not key or not isinstance(descriptor, dict) or set(descriptor) != {"dtype", "shape", "data_offsets"}:
            raise ArtifactError(f"Malformed tensor descriptor {key!r}")
        shape = _shape(descriptor["shape"], key, allow_zero=True)
        dtype = descriptor["dtype"]
        if not isinstance(dtype, str) or dtype not in _DTYPE_BYTES:
            raise ArtifactError(f"Unsupported safe tensor dtype {dtype!r}")
        offsets = descriptor["data_offsets"]
        if not isinstance(offsets, list) or len(offsets) != 2 or any(type(n) is not int or n < 0 for n in offsets):
            raise ArtifactError(f"Invalid data offsets for {key}")
        start, end = offsets
        if end < start or end > file_size - 8 - length or end - start != math.prod(shape) * _DTYPE_BYTES[dtype]:
            raise ArtifactError(f"Tensor byte extent/shape mismatch for {key}")
        ranges.append((start, end))
    position = 0
    for start, end in sorted(ranges):
        if start != position:
            raise ArtifactError("Tensor data has overlapping ranges or unclaimed bytes")
        position = end
    if position != file_size - 8 - length:
        raise ArtifactError("Trailing or missing tensor data")
    return header


def inspect_artifact(
    path: str | Path,
    *,
    expected_model: str | None = None,
    expected_shape: tuple[int, ...] | None = None,
    require_envelope: bool = True,
) -> dict[str, Any]:
    header = read_artifact_header(path)
    metadata = dict(header.get("__metadata__", {}))
    tensors = {key: value for key, value in header.items() if key != "__metadata__"}
    envelope = None
    env_key = ENVELOPE_KEY if ENVELOPE_KEY in metadata else LEGACY_ENVELOPE_KEY if LEGACY_ENVELOPE_KEY in metadata else None
    if env_key is not None:
        envelope = ArtifactEnvelope.from_dict(_parse_json(metadata[env_key]))
        validate_artifact(tensors, envelope, expected_model=expected_model, expected_shape=expected_shape)
    elif require_envelope or expected_model is not None or expected_shape is not None:
        raise ArtifactError("Native artifact has no common identity envelope; use an explicit model adapter import")
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {
        "path": str(Path(path).resolve()),
        "sha256": digest.hexdigest(),
        "envelope": envelope.to_dict() if envelope else None,
        "tensors": tensors,
        "metadata": metadata,
    }


def save_artifact(
    path: str | Path,
    tensors: Mapping[str, Any],
    envelope: ArtifactEnvelope,
    *,
    native_metadata: Mapping[str, str] | None = None,
    framework: str = "pt",
    overwrite: bool = False,
) -> Path:
    """Save every supplied native tensor cleanly, preserving dtype and values."""
    validate_artifact(tensors, envelope)
    path = Path(path).expanduser().absolute()
    if path.suffix.lower() != ".safetensors":
        raise ArtifactError("Artifact destination must end in .safetensors")
    metadata = dict(native_metadata or {})
    if any(not isinstance(key, str) or not isinstance(value, str) for key, value in metadata.items()):
        raise ArtifactError("Native metadata keys and values must be strings; no coercion is performed")
    if ENVELOPE_KEY in metadata or LEGACY_ENVELOPE_KEY in metadata:
        raise ArtifactError(f"Native metadata must not overwrite reserved {ENVELOPE_KEY!r}")
    envelope = replace(envelope, tensor_shapes={key: tuple(tensor.shape) for key, tensor in tensors.items()})
    metadata[ENVELOPE_KEY] = _canonical(envelope.to_dict())
    try:
        if framework == "pt":
            from safetensors.torch import save_file

            serialized = {key: tensor.detach().cpu().contiguous().clone() for key, tensor in tensors.items()}
            for key, tensor in serialized.items():
                if (tensor.is_floating_point() or tensor.is_complex()) and not bool(tensor.isfinite().all()):
                    raise ArtifactError(f"Non-finite artifact tensor {key!r}")
        elif framework == "numpy":
            from safetensors.numpy import save_file
            import numpy as np

            serialized = {key: np.array(tensor, copy=True, order="C") for key, tensor in tensors.items()}
            if any(not np.isfinite(tensor).all() for tensor in serialized.values()):
                raise ArtifactError("Non-finite artifact tensor")
        else:
            raise ArtifactError("framework must be pt or numpy")
    except ImportError as exc:
        raise ArtifactError(f"Artifact export requires safetensors and its {framework} backend in the selected runtime") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".safetensors", dir=path.parent)
    os.close(descriptor)
    try:
        save_file(serialized, temporary, metadata=metadata)
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def load_artifact(
    path: str | Path,
    *,
    expected_model: str,
    expected_shape: tuple[int, ...] | None = None,
    framework: str = "pt",
    device: str = "cpu",
) -> tuple[dict[str, Any], ArtifactEnvelope, dict[str, str]]:
    inspected = inspect_artifact(path, expected_model=expected_model, expected_shape=expected_shape)
    envelope = ArtifactEnvelope.from_dict(inspected["envelope"])
    try:
        if framework == "pt":
            from safetensors.torch import load_file

            tensors = load_file(str(path), device=device)
            for key, tensor in tensors.items():
                if (tensor.is_floating_point() or tensor.is_complex()) and not bool(tensor.isfinite().all()):
                    raise ArtifactError(f"Non-finite artifact tensor {key!r}")
        elif framework == "numpy":
            from safetensors.numpy import load_file
            import numpy as np

            if device != "cpu":
                raise ArtifactError("numpy artifact loading supports CPU only")
            tensors = load_file(str(path))
            if any(not np.isfinite(tensor).all() for tensor in tensors.values()):
                raise ArtifactError("Non-finite artifact tensor")
        else:
            raise ArtifactError("framework must be pt or numpy")
    except ImportError as exc:
        raise ArtifactError(f"Artifact loading requires safetensors and its {framework} backend in the selected runtime") from exc
    validate_artifact(tensors, envelope, expected_model=expected_model, expected_shape=expected_shape)
    metadata = {
        key: value
        for key, value in inspected["metadata"].items()
        if key not in {ENVELOPE_KEY, LEGACY_ENVELOPE_KEY}
    }
    return tensors, envelope, metadata


export_artifact = save_artifact
import_artifact = load_artifact
