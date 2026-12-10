from __future__ import annotations

import json
from pathlib import Path

from autoresearch.task import file_hash


MANIFEST_VERSION = 2
RUNTIME_SEARCH_FIELDS = frozenset({"max_evaluations", "num_samplers", "num_evaluators", "max_pending_jobs"})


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


def validate_extension(old: dict, new: dict) -> None:
    if old.keys() != new.keys():
        raise ValueError("Campaign config structure changed")
    for key in old:
        if key == "search":
            old_search = {name: value for name, value in old[key].items()
                          if name not in RUNTIME_SEARCH_FIELDS}
            new_search = {name: value for name, value in new[key].items()
                          if name not in RUNTIME_SEARCH_FIELDS}
            if old_search != new_search:
                raise ValueError(
                    "Only max_evaluations, num_samplers, num_evaluators and max_pending_jobs "
                    "may change when extending a campaign"
                )
            if new[key]["max_evaluations"] < old[key]["max_evaluations"]:
                raise ValueError("Extended campaign cannot reduce max_evaluations")
        elif old[key] != new[key]:
            raise ValueError(f"Campaign config field {key!r} changed")
