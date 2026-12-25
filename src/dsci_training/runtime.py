"""Selected-backend environments, explicit setup, and worker dispatch."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
from importlib import resources, util
import json
import os
from pathlib import Path
import platform
import shlex
import signal
import subprocess
import sys
import tempfile
from typing import Any, Iterator, Sequence

from . import __version__
from .registry import ModelSpec, get_model


class RuntimeErrorWithHint(RuntimeError):
    """An expected runtime failure suitable for concise CLI diagnostics."""


def runtime_root(value: str | Path | None = None) -> Path:
    if value is not None:
        return Path(value).expanduser().resolve()
    configured = os.environ.get("DSCI_RUNTIME_ROOT") or os.environ.get("KEF_RUNTIME_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    data_root = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local/share")))
    return (data_root / "dsci-training/runtimes").expanduser().resolve()


def _python(directory: Path) -> Path:
    return directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _requirements(model: ModelSpec) -> str:
    return resources.files("dsci_training").joinpath(f"environments/{model.backend}.txt").read_text(
        encoding="utf-8"
    )


def package_source(value: str | None = None) -> str:
    if value is not None:
        path = Path(value).expanduser().resolve()
        if not path.exists() or not (path.is_dir() or path.suffix == ".whl"):
            raise ValueError("--package-source must name an existing project directory or wheel")
        return str(path)
    project = Path(__file__).resolve().parents[2]
    if (project / "pyproject.toml").is_file() and (project / "src/dsci_training").is_dir():
        return str(project)
    return f"dsci-training=={__version__}"


def setup_plan(
    model: ModelSpec,
    *,
    root: str | Path | None = None,
    python: str | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    selected_source = package_source(source)
    requirements = _requirements(model)
    provenance = {
        "schema_version": 1,
        "backend": model.backend,
        "frontend_version": __version__,
        "requirements_sha256": hashlib.sha256(requirements.encode()).hexdigest(),
        "source": selected_source,
        "platform": platform.system(),
        "machine": platform.machine(),
        "python": python or sys.executable,
    }
    fingerprint = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()[:20]
    destination = runtime_root(root) / model.backend / fingerprint
    requirements_path = destination / "dsci-requirements.txt"
    executable = str(_python(destination))
    install_source_cmd = [
        executable, "-m", "pip", "--disable-pip-version-check", "install", "--no-input", "--no-deps",
    ]
    if Path(selected_source).is_dir():
        install_source_cmd.extend(["-e", selected_source])
    else:
        install_source_cmd.append(selected_source)
    commands = [
        [python or sys.executable, "-m", "venv", str(destination)],
        [
            executable, "-m", "pip", "--disable-pip-version-check", "install", "--no-input",
            "-r", str(requirements_path),
        ],
        install_source_cmd,
    ]
    return {
        "model": model.id,
        "backend": model.backend,
        "destination": str(destination),
        "requirements": requirements,
        "commands": commands,
        "provenance": provenance,
    }


def _child_environment() -> dict[str, str]:
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(key, None)
    env["PYTHONNOUSERSITE"] = "1"
    return env


def run_command(command: Sequence[str], *, capture: bool = False) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            list(command),
            check=True,
            text=True,
            capture_output=capture,
            env=_child_environment(),
            stdin=subprocess.DEVNULL,
        )
    except FileNotFoundError as exc:
        raise RuntimeErrorWithHint(f"Executable not found: {command[0]}") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "").strip() if capture else "See the installer output above."
        raise RuntimeErrorWithHint(
            f"Command exited with status {exc.returncode}: {shlex.join(command)}\n{detail}"
        ) from exc


def _atomic_json(path: Path, value: Any) -> None:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def _setup_lock(path: Path) -> Iterator[None]:
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise RuntimeErrorWithHint(
            f"Setup is locked at {path}. If its process has stopped, remove that lock and retry."
        ) from exc
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(str(os.getpid()))
        yield
    finally:
        path.unlink(missing_ok=True)


def install_runtime(
    model: ModelSpec,
    *,
    root: str | Path | None = None,
    python: str | None = None,
    source: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    plan = setup_plan(model, root=root, python=python, source=source)
    if dry_run:
        return plan
    selected_python = python or sys.executable
    version = run_command(
        [
            selected_python, "-c",
            "import sys,json; print(json.dumps(list(sys.version_info[:2])))",
        ],
        capture=True,
    )
    major, minor = json.loads(version.stdout)
    if (major, minor) < (3, 10):
        raise RuntimeErrorWithHint("Worker environments require Python 3.10 or newer; pass --python PATH")
    destination = Path(plan["destination"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with _setup_lock(destination.parent / ".setup.lock"):
        marker = destination / "dsci-runtime.json"
        if marker.is_file() and _python(destination).is_file():
            _atomic_json(destination.parent / "active.json", {"directory": destination.name})
            return {**plan, "status": "already-installed"}
        if destination.exists():
            raise RuntimeErrorWithHint(
                f"Incomplete runtime at {destination}. Move that directory aside and retry setup."
            )
        run_command(plan["commands"][0])
        (destination / "dsci-requirements.txt").write_text(plan["requirements"], encoding="utf-8")
        for command in plan["commands"][1:]:
            run_command(command)
        frozen = run_command([str(_python(destination)), "-m", "pip", "freeze", "--all"], capture=True)
        (destination / "installed-requirements.txt").write_text(frozen.stdout, encoding="utf-8")
        _atomic_json(marker, {"schema_version": 1, "provenance": plan["provenance"]})
        _atomic_json(destination.parent / "active.json", {"directory": destination.name})
    return {**plan, "status": "installed"}


def find_runtime(model: ModelSpec, root: str | Path | None = None) -> Path:
    backend = runtime_root(root) / model.backend
    pointer = backend / "active.json"
    if not pointer.is_file():
        raise RuntimeErrorWithHint(f"Runtime missing for {model.id}. Run: dsci-train setup --model {model.id}")
    try:
        directory = json.loads(pointer.read_text(encoding="utf-8"))["directory"]
        if not isinstance(directory, str) or len(directory) != 20 or any(c not in "0123456789abcdef" for c in directory):
            raise ValueError("invalid directory")
        destination = backend / directory
        if destination.is_symlink():
            raise ValueError("runtime directory must not be a symlink")
        marker_path = destination / "dsci-runtime.json"
        if not marker_path.is_file():
            marker_path = destination / "kef-runtime.json"
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        provenance = marker["provenance"]
        if provenance["backend"] != model.backend:
            raise ValueError("runtime backend mismatch")
        if provenance["requirements_sha256"] != hashlib.sha256(_requirements(model).encode()).hexdigest():
            raise ValueError("dependency manifest changed")
        if not _python(destination).is_file():
            raise ValueError("worker Python is missing")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeErrorWithHint(
            f"Runtime for {model.id} is incomplete or stale ({exc}). Run dsci-train setup --model {model.id}."
        ) from exc
    return destination


def _current_env_has_ml() -> bool:
    return util.find_spec("torch") is not None and util.find_spec("diffusers") is not None


def _accelerator_probe(python_exe: str) -> dict[str, Any]:
    probe = run_command(
        [
            python_exe, "-c",
            "import json,sys,torch,diffusers,transformers,safetensors; "
            "mps = bool(getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available()); "
            "print(json.dumps({'python':sys.version.split()[0], 'torch':torch.__version__, "
            "'diffusers':diffusers.__version__, 'transformers':transformers.__version__, "
            "'cuda_available':torch.cuda.is_available(), 'cuda_version':torch.version.cuda, "
            "'mps_available':mps, 'device_count':torch.cuda.device_count()}))",
        ],
        capture=True,
    )
    return json.loads(probe.stdout)


def doctor(model: ModelSpec, root: str | Path | None = None) -> dict[str, Any]:
    report: dict[str, Any] = {
        "schema_version": 1,
        "model": model.id,
        "backend": model.backend,
        "status": model.status,
        "ready": False,
    }
    try:
        try:
            directory = find_runtime(model, root)
            python_exe = str(_python(directory))
            location = str(directory)
        except RuntimeErrorWithHint:
            if not _current_env_has_ml():
                raise
            python_exe = sys.executable
            location = "in-process"
        info = _accelerator_probe(python_exe)
        report.update(runtime=location, probe=info)
        report["ready"] = bool(info["cuda_available"] or info["mps_available"])
        if not report["ready"]:
            report["error"] = "Runtime installed, but neither CUDA nor MPS is available."
    except (RuntimeErrorWithHint, ValueError, OSError) as exc:
        report["error"] = str(exc)
    return report


def dispatch(
    config: Any,
    *,
    resume: bool = False,
    root: str | Path | None = None,
    in_process: bool = False,
) -> int:
    if in_process:
        from .engine import run_training

        result = run_training(config, resume=resume)
        return (
            128 + (result.get("signal") or 2)
            if isinstance(result, dict) and result.get("status") == "cancelled"
            else 0
        )
    python_exe: str | None = None
    try:
        directory = find_runtime(get_model(config.model), root)
        python_exe = str(_python(directory))
        env = _child_environment()
    except RuntimeErrorWithHint:
        if not _current_env_has_ml():
            raise
        python_exe = sys.executable
        env = os.environ.copy()
    job = {"schema_version": 1, "config": config.to_dict(), "resume": resume}
    with tempfile.TemporaryDirectory(prefix="dsci-job-") as temporary:
        path = Path(temporary) / "job.json"
        path.write_text(json.dumps(job, indent=2, allow_nan=False), encoding="utf-8")
        command = [python_exe, "-m", "dsci_training.worker", str(path)]
        child = subprocess.Popen(
            command,
            env=env,
            stdin=subprocess.DEVNULL,
            start_new_session=os.name != "nt",
        )
        previous: dict[int, Any] = {}

        def forward(signum: int, frame: Any) -> None:
            if child.poll() is None:
                try:
                    if os.name != "nt":
                        os.killpg(child.pid, signum)
                    else:
                        child.send_signal(signum)
                except ProcessLookupError:
                    pass

        try:
            for signum in (signal.SIGINT, signal.SIGTERM):
                previous[signum] = signal.signal(signum, forward)
            code = child.wait()
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
    return code if code >= 0 else 128 - code
