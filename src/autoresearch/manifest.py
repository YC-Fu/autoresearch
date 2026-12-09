from __future__ import annotations

import json
from pathlib import Path

from autoresearch.task import file_hash


MANIFEST_VERSION = 2


def read_manifest(run: Path) -> dict:
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest["version"] != MANIFEST_VERSION:
        raise ValueError(f"Unsupported campaign manifest version {manifest['version']}; use the engine version that created the run")
    if not isinstance(manifest.get("task_hashes"), dict) or not manifest["task_hashes"]:
        raise ValueError("Campaign manifest requires frozen task hashes")
    return manifest


def input_hashes(directory: Path) -> dict[str, str]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {directory}")
    return {path.relative_to(directory).as_posix(): file_hash(path)
            for path in sorted(directory.rglob("*")) if path.is_file()}
