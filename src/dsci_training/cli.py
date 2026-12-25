"""User-facing CLI for DSCI concept embedding training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import sys
from typing import Any, Sequence

from . import __version__
from .config import RECIPES, TrainingConfig, effective_memory_mode, read_config, resolve_config
from .registry import ALIASES, get_model, list_models
from .runtime import RuntimeErrorWithHint, dispatch, doctor, install_runtime


class Parser(argparse.ArgumentParser):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("allow_abbrev", False)
        super().__init__(*args, **kwargs)


def _json(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))


def _selection_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", action="append", metavar="ID", help="Model ID; repeat for multiple selected models")
    for entry in list_models():
        parser.add_argument(
            f"--{entry.id}",
            dest="selected_models",
            action="append_const",
            const=entry.id,
            help=f"Install {entry.id} dependencies",
        )
    parser.add_argument(
        "--flux-klein-9b",
        dest="selected_models",
        action="append_const",
        const="flux-klein-9b-base",
        help="Alias selecting Klein Base 9B",
    )


def _setup_flags(parser: argparse.ArgumentParser) -> None:
    _selection_flags(parser)
    parser.add_argument("--runtime-root", type=Path, help="Isolated environment root (or DSCI_RUNTIME_ROOT)")
    parser.add_argument("--python", help="Python executable (3.10+) for creating environments")
    parser.add_argument("--package-source", help="Local source project or wheel for the worker engine")
    parser.add_argument("--dry-run", action="store_true", help="Print selected dependencies and commands without installing")


def build_parser(*, help_all: bool = False) -> argparse.ArgumentParser:
    parser = Parser(
        prog="dsci-train",
        description="Train DSCI concept embeddings through one CLI across all six model families.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    models = sub.add_parser("models", help="List supported model IDs and best-results defaults")
    models.add_argument("--json", action="store_true", help="Print machine-readable model registry")
    for name in ("setup", "install"):
        setup = sub.add_parser(name, help="Install only selected model dependencies; prompt when omitted")
        _setup_flags(setup)
    diagnostic = sub.add_parser("doctor", help="Check installed runtime and accelerator availability")
    diagnostic.add_argument("--model", required=True)
    diagnostic.add_argument("--runtime-root", type=Path)
    diagnostic.add_argument("--json", action="store_true")
    train = sub.add_parser("train", help="Start a new concept-bank training run")
    job = train.add_argument_group("job")
    job.add_argument("--config", type=Path, help="YAML/JSON configuration; explicit flags override it")
    for flag in ("model", "data", "output"):
        job.add_argument(
            f"--{flag}",
            default=argparse.SUPPRESS,
            help={
                "model": "Registered model ID (see models)",
                "data": "Image folder, .jsonl, or .json dataset manifest",
                "output": "New run directory",
            }[flag],
        )
    job.add_argument("--resume", action="store_true", help="Resume the latest complete checkpoint in output")
    learning = train.add_argument_group("learning")
    learning.add_argument("--tokens", type=int, default=argparse.SUPPRESS, help="Concept bank length; model default")
    learning.add_argument("--lr", type=float, default=argparse.SUPPRESS, help="Learning rate; model default")
    learning.add_argument(
        "--optimizer",
        choices=("adamw", "adamw8bit", "prodigy"),
        default=argparse.SUPPRESS,
        help="Optimizer (default: adamw)",
    )
    learning.add_argument(
        "--schedule",
        choices=("constant", "linear", "cosine", "one-cycle"),
        default=argparse.SUPPRESS,
        help="LR schedule (model default; one-cycle for qwen-image, constant otherwise)",
    )
    learning.add_argument(
        "--caption-mode",
        choices=("paired", "templates", "none"),
        default=argparse.SUPPRESS,
        help="Caption mode: paired (.txt/manifest), templates (A1111 style-neutral), or none",
    )
    practical = train.add_argument_group("practical controls")
    for flag, description in {
        "steps": "Total optimizer updates",
        "resolution": "Square image resolution (default: 512)",
        "batch-size": "Images per microbatch (default: 1)",
        "accumulation": "Microbatches per optimizer update (default: 1)",
        "save-every": "Checkpoint + safetensors export interval in updates (default: 250)",
        "preview-every": "Preview interval; 0 disables (default: 0)",
        "seed": "Training RNG seed (default: 42)",
    }.items():
        practical.add_argument(f"--{flag}", type=int, default=argparse.SUPPRESS, help=description)
    practical.add_argument("--dry-run", action="store_true", help="Resolve configuration only; no downloads or output writes")
    practical.add_argument("--in-process", action="store_true", help="Run directly in the current Python environment")
    practical.add_argument("--help-all", action="store_true", help="Show operational flags too")
    advanced = train.add_argument_group("operational controls")
    advanced_options = {
        "warmup-steps": (int, "Warmup optimizer updates (default: 0)"),
        "lr-end-ratio": (float, "Final/base LR for linear or cosine (default: 0)"),
        "weight-decay": (float, "Explicit optimizer weight decay (default: 0)"),
        "max-grad-norm": (float, "Gradient clipping threshold (default: 1)"),
        "init-from": (str, "Compatible artifact warm start; fresh optimizer state"),
        "model-path": (str, "Local model directory or Hugging Face repo ID"),
        "revision": (str, "Optional Hugging Face revision/commit"),
        "memory": (str, "auto, standard, or low (auto uses standard on >=36 GiB VRAM, CPU, and MPS)"),
        "device": (str, "Training device (default: cuda)"),
        "precision": (str, "bfloat16, float16, or float32 (default: bfloat16)"),
        "recipe": (str, f"Named recipe preset: {', '.join(RECIPES)}"),
    }
    for flag, (kind, description) in advanced_options.items():
        advanced.add_argument(
            f"--{flag}",
            type=kind,
            default=argparse.SUPPRESS,
            help=description if help_all else argparse.SUPPRESS,
        )
    advanced.add_argument(
        "--allow-empty-captions",
        action=argparse.BooleanOptionalAction,
        default=argparse.SUPPRESS,
        help="Allow missing/empty captions in paired mode" if help_all else argparse.SUPPRESS,
    )
    advanced.add_argument(
        "--offline",
        action=argparse.BooleanOptionalAction,
        default=argparse.SUPPRESS,
        help="Force local_files_only when loading Hugging Face models" if help_all else argparse.SUPPRESS,
    )
    advanced.add_argument(
        "--runtime-root",
        type=Path,
        help="Isolated environment root" if help_all else argparse.SUPPRESS,
    )
    resume = sub.add_parser("resume", help="Resume a run without changing its original schedule horizon")
    resume.add_argument("run", type=Path)
    resume.add_argument("--runtime-root", type=Path)
    resume.add_argument("--in-process", action="store_true")
    resume.add_argument("--dry-run", action="store_true", help="Print recovered configuration without executing")
    inspect = sub.add_parser("inspect", help="Read safetensors metadata/shapes without loading tensor libraries")
    inspect.add_argument("artifact", type=Path)
    convert = sub.add_parser("convert-config", help="Create a reviewable migration draft; unsupported keys are reported")
    convert.add_argument("--from", dest="source", type=Path, required=True, help="Legacy JSON/YAML; Python files are never executed")
    convert.add_argument("--output", type=Path, help="New JSON draft destination; default prints to stdout")
    return parser


def select_models(args: argparse.Namespace) -> list[str]:
    requested = list(args.model or []) + list(args.selected_models or [])
    if not requested:
        if not sys.stdin.isatty():
            raise ValueError("No model selected and stdin is non-interactive. Use setup --model MODEL (see models).")
        entries = list_models()
        print("Select models to install (only their backend dependencies will be installed):", file=sys.stderr)
        for index, entry in enumerate(entries, start=1):
            print(f"  {index}. {entry.id} — {entry.checkpoint}", file=sys.stderr)
        print("Enter numbers separated by spaces or commas; blank cancels: ", end="", file=sys.stderr, flush=True)
        answer = sys.stdin.readline().strip()
        if not answer:
            raise ValueError("No models selected; installation cancelled")
        for item in answer.replace(",", " ").split():
            if not item.isdigit() or not 1 <= int(item) <= len(entries):
                raise ValueError(f"Invalid selection {item!r}; enter model numbers between 1 and {len(entries)}")
            requested.append(entries[int(item) - 1].id)
    result = []
    for model_id in requested:
        canonical = get_model(model_id).id
        if canonical != model_id:
            print(f"Model alias {model_id} resolves to {canonical}.", file=sys.stderr)
        if canonical not in result:
            result.append(canonical)
    return result


def _train(args: argparse.Namespace) -> int:
    controls = {"command", "config", "dry_run", "help_all", "runtime_root", "resume", "in_process"}
    overrides = {key: value for key, value in vars(args).items() if key not in controls}
    config = resolve_config(args.config, overrides)
    original = overrides.get("model")
    if original in ALIASES:
        print(f"Model alias {original} resolves to {config.model}.", file=sys.stderr)
    if args.dry_run:
        _json(
            {
                "schema_version": 1,
                "dry_run": True,
                "config": config.to_dict(),
                "memory_profile": effective_memory_mode(config),
                "model": get_model(config.model).to_dict(),
            }
        )
        return 0
    return dispatch(config, resume=args.resume, root=args.runtime_root, in_process=args.in_process)


def inspect_artifact(path: Path) -> dict[str, Any]:
    path = path.expanduser().resolve()
    if path.suffix != ".safetensors":
        raise ValueError("inspect accepts .safetensors artifacts; pickle checkpoints are never loaded")
    size = path.stat().st_size
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("Truncated safetensors header")
        header_size = struct.unpack("<Q", prefix)[0]
        if header_size > 16 * 1024 * 1024 or header_size > size - 8:
            raise ValueError("Invalid or excessive safetensors header length")
        header = json.loads(stream.read(header_size))
    if not isinstance(header, dict):
        raise ValueError("Safetensors header must be an object")
    tensors = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(entry, dict) or not all(key in entry for key in ("dtype", "shape", "data_offsets")):
            raise ValueError(f"Invalid tensor header for {name}")
        offsets = entry["data_offsets"]
        shape = entry["shape"]
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(item) is not int for item in offsets)
            or not 0 <= offsets[0] <= offsets[1] <= size - 8 - header_size
            or not isinstance(shape, list)
            or any(type(item) is not int or item < 0 for item in shape)
        ):
            raise ValueError(f"Invalid shape or byte offsets for tensor {name}")
        tensors[name] = {"dtype": entry["dtype"], "shape": shape}
    return {"path": str(path), "metadata": header.get("__metadata__", {}), "tensors": tensors}


def _convert(args: argparse.Namespace) -> int:
    from dataclasses import fields

    raw = read_config(args.source)
    accepted = {item.name for item in fields(TrainingConfig)} - {"origins"}
    supported = {key: value for key, value in raw.items() if key in accepted}
    unsupported = {key: value for key, value in raw.items() if key not in accepted}
    for key in ("data", "output", "init_from"):
        value = supported.get(key)
        if isinstance(value, str):
            supported[key] = str((args.source.expanduser().resolve().parent / Path(value).expanduser()).resolve())
    supported["schema_version"] = 1
    report = {"draft": supported, "unsupported": unsupported, "requires_review": True}
    if args.output:
        destination = args.output.expanduser().resolve()
        if destination.suffix.lower() != ".json":
            raise ValueError("Conversion output must have a .json suffix")
        with destination.open("x", encoding="utf-8") as stream:
            json.dump(supported, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(f"Wrote draft to {destination}. Review before training.", file=sys.stderr)
    _json(report)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    help_all = "--help-all" in arguments
    if help_all:
        arguments = ["--help" if value == "--help-all" else value for value in arguments]
    parser = build_parser(help_all=help_all)
    args = parser.parse_args(arguments)
    try:
        if args.command == "models":
            if args.json:
                _json({"models": [model.to_dict() for model in list_models()], "aliases": ALIASES})
            else:
                for model in list_models():
                    print(f"{model.id:<26} tokens={model.tokens:<2} lr={model.lr:<8} schedule={model.schedule:<9} {model.checkpoint}")
                print("\nAlias: flux-klein-9b -> flux-klein-9b-base.")
            return 0
        if args.command in {"setup", "install"}:
            selected = select_models(args)
            results = []
            installed_backends: set[str] = set()
            for model_id in selected:
                model = get_model(model_id)
                if model.backend in installed_backends:
                    continue
                results.append(
                    install_runtime(
                        model,
                        root=args.runtime_root,
                        python=args.python,
                        source=args.package_source,
                        dry_run=args.dry_run,
                    )
                )
                installed_backends.add(model.backend)
            _json({"selected_models": selected, "dry_run": args.dry_run, "runtimes": results})
            return 0
        if args.command == "doctor":
            report = doctor(get_model(args.model), args.runtime_root)
            if args.json:
                _json(report)
            else:
                print(f"{report['model']}: {'ready' if report['ready'] else 'not ready'}")
                if "runtime" in report:
                    print(f"Runtime: {report['runtime']}")
                if "error" in report:
                    print(report["error"])
            return 0 if report["ready"] else 1
        if args.command == "train":
            return _train(args)
        if args.command == "resume":
            run = args.run.expanduser().resolve()
            payload = read_config(run / "resolved-config.json")
            config = TrainingConfig.from_dict(payload)
            if config.output != run:
                raise ValueError("Run directory differs from recorded output; moved-run resume is not supported")
            if args.dry_run:
                _json({"schema_version": 1, "dry_run": True, "resume": True, "config": config.to_dict()})
                return 0
            return dispatch(config, resume=True, root=args.runtime_root, in_process=args.in_process)
        if args.command == "inspect":
            _json(inspect_artifact(args.artifact))
            return 0
        if args.command == "convert-config":
            return _convert(args)
    except KeyboardInterrupt:
        print("Cancelled.", file=sys.stderr)
        return 130
    except (ValueError, OSError, RuntimeErrorWithHint) as exc:
        print(f"dsci-train: error: {exc}", file=sys.stderr)
        return 2
    return 0


def install_main(argv: Sequence[str] | None = None) -> int:
    return main(["setup", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    raise SystemExit(main())
