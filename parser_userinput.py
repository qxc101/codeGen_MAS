#!/usr/bin/env python3
"""
OOPMAS - Step 1: User Input Intake

Accepts:
- task description from a text file
- files (dataset paths, optional metadata/pbm config)
- constraints (YAML or JSON)

Produces:
- a normalized request.json in a run directory
- optionally stages input files
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import uuid
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Dict, List, Union

try:
    import yaml  # pyyaml
except ImportError:
    yaml = None


# -----------------------------
# Data models
# -----------------------------

@dataclass
class FileSpec:
    """Describes an input file (dataset, metadata, pbm config, etc.)."""
    kind: str                 # e.g., "dataset", "metadata", "pbm_config", "other"
    path: str                 # local path
    description: str = ""     # optional note


@dataclass
class Constraints:
    """User constraints; keep flexible (dict-like) for now."""
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class UserRequest:
    run_id: str
    created_utc: str
    task_description: str
    domain: str = "general"          # optional; e.g., hydrology, agro_flux
    files: List[FileSpec] = field(default_factory=list)
    constraints: Constraints = field(default_factory=Constraints)


# -----------------------------
# Helpers
# -----------------------------

def utc_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def ensure_nonempty(s: str, name: str) -> None:
    if not isinstance(s, str) or not s.strip():
        raise ValueError(f"{name} must be a non-empty string.")


def read_text_file(path: Union[str, Path]) -> str:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Task file not found: {p}")
    if p.is_dir():
        raise IsADirectoryError(f"Task file path is a directory: {p}")
    text = p.read_text(encoding="utf-8")
    ensure_nonempty(text, "task_description (from task file)")
    return text.strip()


def load_yaml_or_json(path: Union[str, Path]) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Constraints file not found: {path}")

    text = path.read_text(encoding="utf-8")

    if path.suffix.lower() == ".json":
        return json.loads(text)

    if path.suffix.lower() in {".yml", ".yaml"}:
        if yaml is None:
            raise RuntimeError("pyyaml is not installed. Install with: pip install pyyaml")
        return yaml.safe_load(text) or {}

    try:
        return json.loads(text)
    except Exception:
        if yaml is None:
            raise RuntimeError("Unknown constraints format and pyyaml not installed.")
        return yaml.safe_load(text) or {}


def validate_file_specs(files: List[FileSpec]) -> None:
    for f in files:
        if not f.kind:
            raise ValueError("Each file must have a non-empty 'kind'.")
        p = Path(f.path)
        if not p.exists():
            raise FileNotFoundError(f"File not found: {f.path}")


def normalize_files(file_args: List[str]) -> List[FileSpec]:
    """
    Accepts repeated args like:
      --file dataset:/path/to/data.zarr
      --file metadata:/path/to/static.csv
    """
    out: List[FileSpec] = []
    for item in file_args:
        if ":" not in item:
            raise ValueError(f"Invalid --file '{item}'. Use kind:/path/to/file")
        kind, path = item.split(":", 1)
        out.append(FileSpec(kind=kind.strip(), path=path.strip()))
    return out


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def stage_inputs(run_dir: Path, files: List[FileSpec], mode: str) -> List[FileSpec]:
    """
    mode:
      - "copy": copy input files into run_dir/inputs/
      - "symlink": symlink into run_dir/inputs/
      - "none": don't stage; keep original paths
    """
    if mode == "none":
        return files

    inputs_dir = run_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)

    staged: List[FileSpec] = []
    for f in files:
        src = Path(f.path).resolve()
        dst = inputs_dir / src.name

        if dst.exists():
            dst = inputs_dir / f"{src.stem}_{uuid.uuid4().hex[:8]}{src.suffix}"

        if mode == "copy":
            if src.is_dir():
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)
        elif mode == "symlink":
            os.symlink(src, dst, target_is_directory=src.is_dir())
        else:
            raise ValueError(f"Unknown stage mode: {mode}")

        staged.append(FileSpec(kind=f.kind, path=str(dst), description=f.description))

    return staged


# -----------------------------
# Main
# -----------------------------

def main() -> int:
    parser = argparse.ArgumentParser(prog="oopmas", description="OOPMAS input intake (Step 1).")
    parser.add_argument("--task-file", required=True, help="Path to a .txt file containing the task description.")
    parser.add_argument("--domain", default="general", help="Domain tag (e.g., hydrology, agro_flux).")
    parser.add_argument(
        "--file",
        action="append",
        default=[],
        help="Input file spec as kind:/path/to/file (repeatable). Example: --file dataset:/data/camels.zarr",
    )
    parser.add_argument(
        "--constraints",
        required=False,
        help="Path to constraints file (YAML or JSON).",
    )
    parser.add_argument(
        "--run-dir",
        default="runs",
        help="Base directory to create run folders.",
    )
    parser.add_argument(
        "--stage-inputs",
        choices=["none", "copy", "symlink"],
        default="none",
        help="Whether to stage inputs into the run folder.",
    )

    args = parser.parse_args()

    ensure_nonempty(args.domain, "domain")
    task_description = read_text_file(args.task_file)

    run_id = uuid.uuid4().hex[:10]
    run_dir = Path(args.run_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    files = normalize_files(args.file)
    validate_file_specs(files)

    constraints_dict: Dict[str, Any] = {}
    if args.constraints:
        constraints_dict = load_yaml_or_json(args.constraints)

    files = stage_inputs(run_dir, files, args.stage_inputs)

    req = UserRequest(
        run_id=run_id,
        created_utc=utc_iso(),
        task_description=task_description,
        domain=args.domain.strip(),
        files=files,
        constraints=Constraints(raw=constraints_dict),
    )

    out = asdict(req)
    out["constraints"] = req.constraints.raw
    write_json(run_dir / "request.json", out)

    print(json.dumps(
        {"run_id": run_id, "run_dir": str(run_dir), "request_json": str(run_dir / "request.json")},
        indent=2
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
