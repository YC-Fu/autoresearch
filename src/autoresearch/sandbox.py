from __future__ import annotations

import difflib
import hashlib
import json
import shutil
from pathlib import Path

from autoresearch.config import ROOT


HYPOTHESIS_FIELDS = {"hypothesis", "last_round_diagnosis", "axis", "expected_slice_impact"}


def create_sandbox(path: Path, parent: Path, brief: str, sample_dir: Path) -> dict[str, str]:
    path.mkdir()
    workspace = path / "workspace"
    workspace.mkdir()
    sample = path / "data_sample"
    sample.mkdir()
    shutil.copyfile(parent, workspace / "solution.py")
    for local, source in {"AGENTS.md": ROOT / "sandbox_agents.md", "program.md": ROOT / "program.md",
                          "data_sample/train.pkl": sample_dir / "train.pkl",
                          "data_sample/val.pkl": sample_dir / "val.pkl"}.items():
        shutil.copyfile(source, path / local)
    (path / "round_brief.md").write_text(brief)
    frozen = {name: hashlib.sha256((path / name).read_bytes()).hexdigest()
              for name in ("AGENTS.md", "program.md", "round_brief.md", "data_sample/train.pkl", "data_sample/val.pkl")}
    for name in frozen:
        (path / name).chmod(0o444)
    return frozen


def capture_sandbox(path: Path, parent: Path, frozen: dict[str, str], output: Path) -> dict:
    allowed_dirs = {"data_sample", "workspace"}
    allowed_files = frozen.keys() | {"workspace/solution.py", "workspace/hypothesis.json"}
    found = set()
    for entry in path.rglob("*"):
        name = entry.relative_to(path).as_posix()
        if entry.is_symlink() or not ((entry.is_dir() and name in allowed_dirs)
                                      or (entry.is_file() and name in allowed_files)):
            raise ValueError(f"Sandbox file is outside the allowlist: {name}")
        found.add(name)
    if found != allowed_dirs | allowed_files:
        raise ValueError(f"Missing sandbox files: {sorted((allowed_dirs | allowed_files) - found)}")
    for name, checksum in frozen.items():
        if hashlib.sha256((path / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Sandbox read-only input was changed: {name}")
    solution = path / "workspace" / "solution.py"
    hypothesis = json.loads((path / "workspace" / "hypothesis.json").read_text())
    if (not isinstance(hypothesis, dict) or hypothesis.keys() != HYPOTHESIS_FIELDS
            or any(not isinstance(value, str) or not value.strip() for value in hypothesis.values())):
        raise ValueError("hypothesis.json requires four non-empty string fields")
    diff = difflib.unified_diff(parent.read_text().splitlines(keepends=True),
                                solution.read_text().splitlines(keepends=True),
                                fromfile="parent/solution.py", tofile="workspace/solution.py")
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(solution, output / "solution.py")
    shutil.copyfile(path / "workspace" / "hypothesis.json", output / "hypothesis.json")
    shutil.copyfile(path / "round_brief.md", output / "round_brief.md")
    (output / "proposal.diff").write_text("".join(diff))
    return hypothesis
