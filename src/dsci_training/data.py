"""Deterministic, content-addressed datasets with paired, template, or empty captions."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

MANIFEST_SCHEMA_VERSION = 1
MANIFEST_FORMAT = "dsci-training-dataset"
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"})
DEFAULT_TEMPLATES = (
    "a painting",
    "an illustration",
    "an artwork",
    "a rendering",
    "a composition",
    "a picture",
    "a close-up painting",
    "a detailed illustration",
    "a stylized painting",
    "a vibrant artwork",
    "a clean painting",
    "a bright painting",
    "a dark painting",
    "a rendition",
    "a nice painting",
    "a large painting",
)


class DatasetError(ValueError):
    """Invalid or changed data, with a source-specific diagnostic."""


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def hash_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _hash_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise DatasetError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def _read_json(text: str) -> Any:
    def invalid_constant(value: str) -> None:
        raise DatasetError(f"Non-finite JSON value {value}")

    return json.loads(text, object_pairs_hook=_object, parse_constant=invalid_constant)


def _contained_file(root: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise DatasetError(f"{label}: expected a nonempty local path")
    if "://" in value:
        raise DatasetError(f"{label}: remote URLs are not dataset paths")
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        raise DatasetError(f"{label}: path escapes dataset root: {value!r}")
    if not path.is_file():
        raise DatasetError(f"{label}: missing file: {path}")
    return path


def _nonempty(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DatasetError(f"{label}: expected a nonempty string")
    return value


def _check_digest(value: Any, actual: str, label: str) -> None:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise DatasetError(f"{label}: expected a lowercase SHA-256 digest")
    if value != actual:
        raise DatasetError(f"{label}: content hash mismatch; the file changed")


def _image_dimensions(path: Path) -> tuple[int, int]:
    try:
        from PIL import Image
    except ImportError as exc:
        raise DatasetError("Image validation requires Pillow; install the data dependencies") from exc
    try:
        with Image.open(path) as image:
            dimensions = image.size
            image.verify()
        return dimensions
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise DatasetError(f"Unreadable or unsafe image: {path}: {exc}") from exc


def template_caption(index: int, templates: tuple[str, ...] = DEFAULT_TEMPLATES) -> str:
    return templates[index % len(templates)]


@dataclass(frozen=True)
class DatasetManifest:
    source: Path
    root: Path
    records: tuple[dict[str, Any], ...]
    sha256: str
    source_sha256: str
    schema_version: int = MANIFEST_SCHEMA_VERSION

    @property
    def fingerprint(self) -> str:
        return self.sha256

    @property
    def train_records(self) -> tuple[dict[str, Any], ...]:
        return tuple(row for row in self.records if row["split"] == "train")

    def __len__(self) -> int:
        return len(self.records)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source": str(self.source),
            "root": str(self.root),
            "sha256": self.sha256,
            "source_sha256": self.source_sha256,
            "count": len(self.records),
            "splits": {
                split: sum(row["split"] == split for row in self.records)
                for split in ("train", "validation", "test")
            },
        }

    def write(self, destination: str | Path) -> Path:
        return write_manifest(self, destination)


def normalize_dataset(
    source: str | Path,
    destination: str | Path | None = None,
    *,
    allow_empty_captions: bool = False,
    caption_mode: str = "paired",
    validate_images: bool = True,
    source_format: str = "auto",
    concept_type: str = "concept",
) -> DatasetManifest:
    """Normalize paired folders, JSONL manifests, or JSON array manifests."""
    del concept_type
    if caption_mode not in ("paired", "templates", "none"):
        raise DatasetError(f"Unknown caption_mode {caption_mode!r}; choose paired, templates, or none")
    if source_format not in ("auto", "generic", "krea", "anima"):
        raise DatasetError(f"Unknown dataset source format {source_format!r}")
    if caption_mode == "none":
        allow_empty_captions = True
    source = Path(source).expanduser().resolve()
    if not source.exists():
        raise DatasetError(f"Dataset does not exist: {source}")
    if source.is_dir():
        candidates = [
            source / name
            for name in ("manifest.final.jsonl", "manifest.jsonl", "dataset-manifest.jsonl", "dataset.json")
        ]
        selected = next((path for path in candidates if path.is_file()), None)
        if selected is not None:
            source = selected
    root = source if source.is_dir() else source.parent
    raw: list[tuple[dict[str, Any], str]] = []
    folder = source.is_dir()
    if folder:
        images = sorted(
            (path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda path: path.relative_to(source).as_posix(),
        )
        has_splits = any(path.relative_to(root).parts[0] in ("train", "val", "validation", "test") for path in images)
        for index, image in enumerate(images):
            relative = image.relative_to(root)
            split = relative.parts[0] if has_splits else "train"
            if split not in ("train", "val", "validation", "test"):
                raise DatasetError(f"{image}: all images must be in explicit split directories when any are used")
            caption_file = image.with_suffix(".txt")
            if caption_mode == "templates":
                caption = template_caption(index)
            elif caption_mode == "none":
                caption = ""
            elif caption_file.is_file():
                caption_file = _contained_file(root, str(caption_file), str(image))
                try:
                    caption = caption_file.read_text(encoding="utf-8")
                except UnicodeError as exc:
                    raise DatasetError(f"Caption must be UTF-8: {caption_file}") from exc
            elif allow_empty_captions:
                caption = ""
            else:
                raise DatasetError(
                    f"Missing caption for {image}; create paired {caption_file.name}, "
                    "pass --caption-mode templates, or pass --allow-empty-captions"
                )
            row: dict[str, Any] = {"image": relative.as_posix(), "caption": caption, "split": split}
            if caption_mode == "paired" and caption_file.is_file():
                row["caption_path"] = caption_file.relative_to(root).as_posix()
            raw.append((row, str(image)))
    elif source.suffix.lower() == ".json":
        try:
            payload = _read_json(source.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as exc:
            raise DatasetError(f"Invalid JSON dataset manifest {source}: {exc}") from exc
        if not isinstance(payload, list):
            raise DatasetError(f"Expected a JSON array in {source}")
        for number, row in enumerate(payload, 1):
            if not isinstance(row, dict):
                raise DatasetError(f"{source}:{number}: each row must be a JSON object")
            raw.append((row, f"{source}:{number}"))
    else:
        if source.suffix.lower() != ".jsonl":
            raise DatasetError(f"Expected an image directory, .jsonl, or .json manifest: {source}")
        try:
            with source.open(encoding="utf-8") as stream:
                for number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    label = f"{source}:{number}"
                    try:
                        row = _read_json(line)
                    except ValueError as exc:
                        raise DatasetError(f"{label}: invalid JSON: {exc}") from exc
                    if not isinstance(row, dict):
                        raise DatasetError(f"{label}: each row must be a JSON object")
                    raw.append((row, label))
        except UnicodeError as exc:
            raise DatasetError(f"Manifest must be UTF-8: {source}") from exc
    if not raw:
        raise DatasetError(f"Dataset has no images: {source}")
    normalized_flags = [
        row.get("format") in {MANIFEST_FORMAT, "kef-training-dataset"} for row, _ in raw
    ]
    if any(normalized_flags) and not all(normalized_flags):
        raise DatasetError("Cannot mix normalized and native rows in one manifest")
    normalized_input = all(normalized_flags)
    if normalized_input:
        roots = {row.get("dataset_root") for row, _ in raw if isinstance(row.get("dataset_root"), str)}
        if len(roots) != 1 or any(not isinstance(row.get("dataset_root"), str) for row, _ in raw):
            raise DatasetError("Normalized rows must share one dataset_root")
        root = Path(roots.pop())
        if not root.is_absolute() or not root.is_dir():
            raise DatasetError("Normalized dataset_root must be an existing absolute directory")
        root = root.resolve()
    records: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()
    seen_hashes: dict[str, str] = {}
    seen_ids: set[str] = set()
    groups: dict[str, str] = {}
    for index, (original, label) in enumerate(raw):
        version = original.get("schema_version", MANIFEST_SCHEMA_VERSION)
        if type(version) is not int or version != MANIFEST_SCHEMA_VERSION:
            raise DatasetError(f"{label}: unsupported manifest schema {version!r}")
        if normalized_input:
            row = original.get("native_metadata")
            if not isinstance(row, dict):
                raise DatasetError(f"{label}: normalized native_metadata must be an object")
            row = dict(row)
        else:
            row = dict(original)
        paths = [row[key] for key in ("image", "path", "image_path") if key in row]
        if not paths:
            raise DatasetError(f"{label}: missing image/path/image_path field")
        image_path = _contained_file(root, paths[0], label)
        if any(_contained_file(root, path, label) != image_path for path in paths[1:]):
            raise DatasetError(f"{label}: conflicting image path aliases")
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise DatasetError(f"{label}: unsupported image extension {image_path.suffix!r}")
        if image_path in seen_paths:
            raise DatasetError(f"{label}: duplicate canonical image path")
        seen_paths.add(image_path)
        if caption_mode == "templates":
            caption = template_caption(index)
        elif caption_mode == "none":
            caption = ""
        else:
            caption = row.get("caption")
            if caption is None and allow_empty_captions:
                caption = ""
            if not isinstance(caption, str) or (not caption.strip() and not allow_empty_captions):
                raise DatasetError(
                    f"{label}: a nonempty paired caption is required; use --caption-mode templates "
                    "or --allow-empty-captions if captions are absent"
                )
        split = row.get("split", "train")
        if split not in ("train", "validation", "val", "test"):
            raise DatasetError(f"{label}: split must be train, validation, or test")
        split = "validation" if split == "val" else split
        digest = hash_file(image_path)
        if digest in seen_hashes:
            raise DatasetError(f"{label}: duplicate image bytes (already in split {seen_hashes[digest]})")
        seen_hashes[digest] = split
        for field_name in ("sha256", "byte_hash"):
            if field_name in row and row[field_name]:
                _check_digest(row[field_name], digest, f"{label}.{field_name}")
        kind = source_format
        if kind == "auto":
            kind = (
                "anima"
                if "image" in row and "id" in row and "group" in row
                else (
                    "krea"
                    if "source_type" in row or "planned_row_digest" in row or "execution_sidecar" in row
                    else "generic"
                )
            )
        if normalized_input:
            kind = original.get("source_format", kind)
        identifier = row.get("sample_id", row.get("id", image_path.relative_to(root).as_posix()))
        _nonempty(identifier, f"{label}.sample_id")
        if identifier in seen_ids:
            raise DatasetError(f"{label}: duplicate sample id {identifier!r}")
        seen_ids.add(identifier)
        for field_name in ("group", "prompt_group"):
            if field_name in row and row[field_name]:
                group = _nonempty(row[field_name], f"{label}.{field_name}")
                key = f"{field_name}:{group}"
                if groups.setdefault(key, split) != split:
                    raise DatasetError(f"{label}: group {group!r} crosses dataset splits")
        caption_digest = None
        if caption_mode == "paired" and "caption_path" in row:
            caption_path = _contained_file(root, row["caption_path"], label)
            if caption_path.read_text(encoding="utf-8").strip() != caption.strip():
                raise DatasetError(f"{label}: paired caption file differs from manifest caption")
            caption_digest = hash_file(caption_path)
        dimensions = _image_dimensions(image_path) if validate_images else None
        record = {
            "format": MANIFEST_FORMAT,
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "dataset_root": str(root),
            "sample_id": identifier,
            "image": image_path.relative_to(root).as_posix(),
            "image_path": str(image_path),
            "caption": caption,
            "split": split,
            "sha256": digest,
            "caption_sha256": caption_digest,
            "source_format": kind,
            "dimensions": list(dimensions) if dimensions else None,
            "native_metadata": row,
        }
        if normalized_input and caption_mode == "paired":
            for field_name in ("sample_id", "image", "caption", "split", "sha256", "caption_sha256"):
                if original.get(field_name) != record[field_name]:
                    raise DatasetError(f"{label}: normalized {field_name} differs from source evidence")
        records.append(record)
    if not any(row["split"] == "train" for row in records):
        raise DatasetError("Dataset has no training rows")
    records.sort(key=lambda row: (row["split"], row["image"], row["sample_id"]))
    semantic = [
        {key: value for key, value in row.items() if key not in ("dataset_root", "image_path")}
        for row in records
    ]
    fingerprint = _hash_json({"schema_version": MANIFEST_SCHEMA_VERSION, "records": semantic})
    source_digest = _hash_json([row for row, _ in raw]) if folder else hash_file(source)
    manifest = DatasetManifest(source, root, tuple(records), fingerprint, source_digest)
    if destination is not None:
        write_manifest(manifest, destination)
    return manifest


def write_manifest(manifest: DatasetManifest, destination: str | Path) -> Path:
    """Publish a new manifest atomically."""
    path = Path(destination).expanduser().absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            for row in manifest.records:
                stream.write(canonical_json(row) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def read_manifest(path: str | Path, **kwargs: Any) -> DatasetManifest:
    return normalize_dataset(path, **kwargs)


load_dataset = normalize_dataset


def verify_dataset(manifest: DatasetManifest) -> None:
    for row in manifest.records:
        path = _contained_file(manifest.root, row["image"], row["sample_id"])
        _check_digest(row["sha256"], hash_file(path), str(path))
        caption_path = row["native_metadata"].get("caption_path")
        if caption_path is not None and row.get("caption_sha256"):
            caption_file = _contained_file(manifest.root, caption_path, row["sample_id"])
            _check_digest(row["caption_sha256"], hash_file(caption_file), str(caption_file))
