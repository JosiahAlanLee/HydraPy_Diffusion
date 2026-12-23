#!/usr/bin/env python3
"""Create or verify a reproducibility manifest for a render round.

This module uses only the standard library so verification does not import
PyTorch, NumPy, OpenCLIP, or the GPU renderer.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

FORMAT = "hydrapy-diffusion-run-v1"
MANIFEST_NAME = "run-manifest.json"
CODE_FILES = (
    "render_round.py",
    "classic_disco.py",
    "hpd_device.py",
    "run_manifest.py",
)
OUTPUT_SUFFIXES = {".png", ".jpg", ".jpeg", ".json", ".txt", ".npz", ".md"}
MODEL_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".bin"}
HERE = Path(__file__).resolve().parent


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path):
    path = Path(path)
    if not path.is_file():
        return {"missing": True}
    return {"size": path.stat().st_size, "sha256": sha256_file(path)}


def _relative_records(root, paths):
    root = Path(root).resolve()
    records = {}
    for path in paths:
        path = Path(path).resolve()
        try:
            name = path.relative_to(root).as_posix()
        except ValueError as exc:
            raise ValueError(f"manifest input escapes its root: {path}") from exc
        records[name] = file_record(path)
    return dict(sorted(records.items()))


def _model_paths(model_root):
    model_root = Path(model_root)
    if not model_root.exists():
        return []
    return sorted(p for p in model_root.rglob("*") if p.is_file() and p.suffix.lower() in MODEL_SUFFIXES)


def _input_paths(jobs):
    paths = []
    for job in jobs:
        for key in ("init", "parent"):
            value = job.get(key)
            if value:
                paths.append(Path(value).expanduser())
    return sorted(set(paths), key=lambda p: str(p))


def _output_paths(round_dir):
    round_dir = Path(round_dir)
    return sorted(
        (p for p in round_dir.rglob("*") if p.is_file()
         and p.name not in {"jobs.json", MANIFEST_NAME}
         and p.suffix.lower() in OUTPUT_SUFFIXES),
        key=lambda p: p.as_posix(),
    )


def build_manifest(round_dir, jobs, status, code_root=HERE, model_root=None):
    """Build a manifest from explicit job data and the current files on disk."""
    round_dir = Path(round_dir).resolve()
    code_root = Path(code_root).resolve()
    model_root = Path(model_root).resolve() if model_root else code_root / "cache" / "models"
    if not isinstance(jobs, list) or not all(isinstance(job, dict) for job in jobs):
        raise ValueError("jobs.json must contain a list of objects")
    ids = [job.get("id") for job in jobs]
    if any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("every job needs a unique non-empty string id")
    for job in jobs:
        if "seed" not in job or isinstance(job["seed"], bool) or not isinstance(job["seed"], int):
            raise ValueError(f"job {job['id']!r} needs an integer seed")

    inputs = {}
    for path in _input_paths(jobs):
        inputs[str(path)] = file_record(path)
    return {
        "format": FORMAT,
        "status": status,
        "round": round_dir.name,
        "jobs": jobs,
        "code": _relative_records(code_root, [code_root / name for name in CODE_FILES]),
        "models": _relative_records(model_root, _model_paths(model_root)),
        "inputs": dict(sorted(inputs.items())),
        "outputs": _relative_records(round_dir, _output_paths(round_dir)),
    }


def _write_json(round_dir, manifest):
    destination = Path(round_dir).resolve() / MANIFEST_NAME
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(destination)


def write_manifest(round_dir, jobs, status, code_root=HERE, model_root=None):
    """Atomically write run-manifest.json and return its dictionary."""
    round_dir = Path(round_dir).resolve()
    manifest = build_manifest(round_dir, jobs, status, code_root, model_root)
    _write_json(round_dir, manifest)
    return manifest


def update_manifest(round_dir, status):
    """Refresh status and outputs without rehashing large code/model/input files."""
    round_dir = Path(round_dir).resolve()
    path = round_dir / MANIFEST_NAME
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT:
        raise ValueError("cannot update an unsupported manifest format")
    manifest["status"] = status
    manifest["outputs"] = _relative_records(round_dir, _output_paths(round_dir))
    _write_json(round_dir, manifest)
    return manifest


def verify_manifest(round_dir, code_root=HERE, model_root=None):
    """Return a list of differences; an empty list means exact reproduction inputs/outputs match."""
    round_dir = Path(round_dir).resolve()
    path = round_dir / MANIFEST_NAME
    recorded = json.loads(path.read_text(encoding="utf-8"))
    if recorded.get("format") != FORMAT:
        return [f"unsupported manifest format: {recorded.get('format')!r}"]
    current = build_manifest(
        round_dir, recorded.get("jobs"), "verification", code_root, model_root
    )
    differences = []
    for section in ("jobs", "code", "models", "inputs", "outputs"):
        if recorded.get(section) != current[section]:
            differences.append(section)
    return differences


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("create", "verify"))
    parser.add_argument("round_dir", type=Path)
    parser.add_argument("--status", default="recorded", help="status used by create")
    args = parser.parse_args(argv)
    round_dir = args.round_dir.resolve()
    try:
        if args.command == "create":
            jobs = json.loads((round_dir / "jobs.json").read_text(encoding="utf-8"))
            manifest = write_manifest(round_dir, jobs, args.status)
            print(json.dumps({"manifest": str(round_dir / MANIFEST_NAME),
                              "jobs": len(manifest["jobs"]),
                              "outputs": len(manifest["outputs"])}, sort_keys=True))
            return 0
        differences = verify_manifest(round_dir)
        if differences:
            print("Manifest mismatch: " + ", ".join(differences), file=sys.stderr)
            return 1
        print("Manifest verified: jobs, code, models, inputs, and outputs match")
        return 0
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
