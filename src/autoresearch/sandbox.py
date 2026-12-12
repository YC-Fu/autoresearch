from __future__ import annotations

import difflib
import json
import shutil
from pathlib import Path

from autoresearch.config import ROOT
from autoresearch.task import file_hash


HYPOTHESIS_FIELDS = {"hypothesis", "last_round_diagnosis", "axis", "expected_slice_impact"}


def create_sandbox(path: Path, parent: Path, brief: str, sample_dir: Path,
                   program_md_path: Path, check_script_path: Path | None = None) -> dict[str, str]:
    path.mkdir()
    (path / "workspace").mkdir()
    (path / "data_sample").mkdir()
    shutil.copyfile(parent, path / "workspace" / "solution.py")
    inputs = {"AGENTS.md": ROOT / "sandbox_agents.md", "program.md": program_md_path}
    if check_script_path is not None:
        inputs["check_solution.py"] = check_script_path
    inputs.update({"data_sample/" + entry.relative_to(sample_dir).as_posix(): entry
                   for entry in sorted(sample_dir.rglob("*")) if entry.is_file()})
    for name, source in inputs.items():
        destination = path / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    (path / "round_brief.md").write_text(brief)
    frozen = {name: file_hash(path / name) for name in (*inputs, "round_brief.md")}
    for name in frozen:
        (path / name).chmod(0o444)
    return frozen


def capture_sandbox(path: Path, parent: Path, frozen: dict[str, str], output: Path) -> dict:
    allowed_dirs = {"data_sample", "workspace"}
    allowed_dirs.update(parent_dir.as_posix() for name in frozen for parent_dir in Path(name).parents
                        if parent_dir != Path("."))
    allowed_files = frozen.keys() | {"workspace/solution.py", "workspace/hypothesis.json"}
    found = set()
    for entry in path.rglob("*"):
        name = entry.relative_to(path).as_posix()
        if "__pycache__" in entry.parts or entry.suffix == ".pyc":
            continue
        if entry.is_symlink() or not ((entry.is_dir() and name in allowed_dirs)
                                      or (entry.is_file() and name in allowed_files)):
            raise ValueError(f"Sandbox file is outside the allowlist: {name}")
        found.add(name)
    if found != allowed_dirs | allowed_files:
        raise ValueError(f"Missing sandbox files: {sorted((allowed_dirs | allowed_files) - found)}")
    for name, checksum in frozen.items():
        if file_hash(path / name) != checksum:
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
