from __future__ import annotations

import json
from pathlib import Path

import pytest

from dsci_training.artifacts import ArtifactError, create_envelope, validate_artifact
from dsci_training.data import DEFAULT_TEMPLATES, DatasetError, normalize_dataset, read_manifest


def _image(path: Path, color: str = "teal") -> None:
    image_module = pytest.importorskip("PIL.Image")
    image_module.new("RGB", (16, 12), color).save(path)


def test_paired_folder_round_trips_to_a_content_addressed_manifest(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    _image(data / "sample.png")
    (data / "sample.txt").write_text("a teal training sample\n", encoding="utf-8")
    manifest = normalize_dataset(data)
    assert len(manifest.records) == 1
    assert manifest.train_records[0]["caption"] == "a teal training sample\n"
    output = tmp_path / "manifest.jsonl"
    manifest.write(output)
    assert read_manifest(output).fingerprint == manifest.fingerprint


def test_folder_rejects_missing_captions_in_paired_mode(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    _image(data / "sample.png")
    with pytest.raises(DatasetError, match="Missing caption"):
        normalize_dataset(data)


def test_caption_modes_templates_none_and_allow_empty(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    _image(data / "a.png", "teal")
    _image(data / "b.png", "coral")

    templated = normalize_dataset(data, caption_mode="templates")
    assert [row["caption"] for row in templated.train_records] == [
        DEFAULT_TEMPLATES[0],
        DEFAULT_TEMPLATES[1 % len(DEFAULT_TEMPLATES)],
    ]

    empty = normalize_dataset(data, caption_mode="none")
    assert [row["caption"] for row in empty.train_records] == ["", ""]

    (data / "a.txt").write_text("", encoding="utf-8")
    (data / "b.txt").write_text("   ", encoding="utf-8")
    allowed = normalize_dataset(data, allow_empty_captions=True)
    assert len(allowed.train_records) == 2


def test_json_array_manifest_supported(tmp_path: Path) -> None:
    img = tmp_path / "item.png"
    _image(img)
    manifest_path = tmp_path / "dataset.json"
    manifest_path.write_text(
        json.dumps([{"image": "item.png", "caption": "oil study", "split": "train"}]),
        encoding="utf-8",
    )
    manifest = normalize_dataset(manifest_path)
    assert len(manifest.train_records) == 1
    assert manifest.train_records[0]["caption"] == "oil study"


def test_jsonl_cannot_escape_the_dataset_root(tmp_path: Path) -> None:
    manifest = tmp_path / "data.jsonl"
    manifest.write_text(json.dumps({"image": "../outside.png", "caption": "x", "split": "train"}) + "\n")
    with pytest.raises(DatasetError, match="escapes dataset root"):
        normalize_dataset(manifest, validate_images=False)


def test_artifact_envelope_is_model_and_shape_specific() -> None:
    envelope = create_envelope("anima", 16)
    validate_artifact({"tokens": {"shape": (16, 1024)}}, envelope, expected_model="anima")
    with pytest.raises(ArtifactError, match="Wrong artifact model"):
        validate_artifact({"tokens": {"shape": (16, 1024)}}, envelope, expected_model="qwen-image")
    with pytest.raises(ArtifactError, match="Bank tensor shape"):
        validate_artifact({"tokens": {"shape": (15, 1024)}}, envelope)
