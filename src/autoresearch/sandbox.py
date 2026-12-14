from __future__ import annotations

import difflib
import json
import shutil
from pathlib import Path

from autoresearch.config import ROOT
from autoresearch.task import file_hash


REQUIRED_HYPOTHESIS_FIELDS = frozenset({"hypothesis", "rationale", "axis", "expected_slice_impact"})
ALLOWED_HYPOTHESIS_FIELDS = REQUIRED_HYPOTHESIS_FIELDS | frozenset({"changes"})


def validate_hypothesis(data: object) -> dict:
    """Validate hypothesis.json (proposer declares changes/hypothesis/rationale only, never self-judges)."""
    if not isinstance(data, dict):
        raise ValueError("hypothesis.json must be a JSON object")
    keys = set(data.keys())
    if not REQUIRED_HYPOTHESIS_FIELDS.issubset(keys):
        missing = sorted(REQUIRED_HYPOTHESIS_FIELDS - keys)
        raise ValueError(f"hypothesis.json missing required fields: {', '.join(missing)}")
    extra = sorted(keys - ALLOWED_HYPOTHESIS_FIELDS)
    if extra:
        raise ValueError(f"hypothesis.json contains unsupported fields: {', '.join(extra)}")
    normalized: dict[str, object] = {}
    for field in sorted(REQUIRED_HYPOTHESIS_FIELDS):
        value = data[field]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"hypothesis.json field {field!r} must be a non-empty string")
        normalized[field] = value.strip()
    if "changes" in data:
        raw_changes = data["changes"]
        if not isinstance(raw_changes, list) or not raw_changes:
            raise ValueError("hypothesis.json field 'changes' must be a non-empty list of strings")
        changes = []
        for item in raw_changes:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("Each item in hypothesis.json 'changes' must be a non-empty string")
            changes.append(item.strip())
        normalized["changes"] = changes[:12]
    else:
        normalized["changes"] = [normalized["hypothesis"]]
    return normalized


def create_sandbox(
    path: Path,
    parent: Path,
    brief: str,
    sample_dir: Path,
    program_md_path: Path,
    *,
    check_script_path: Path | None = None,
    eda_report_text: str | None = None,
    partner_solution_path: Path | None = None,
    ensemble_reference_path: Path | None = None,
    parent_fold0_ref: dict | None = None,
) -> dict[str, str]:
    path.mkdir()
    (path / "workspace").mkdir()
    (path / "data_sample").mkdir()
    shutil.copyfile(parent, path / "workspace" / "solution.py")

    inputs: dict[str, Path] = {
        "AGENTS.md": ROOT / "sandbox_agents.md",
        "program.md": program_md_path,
    }
    if check_script_path is not None:
        inputs["check_solution.py"] = check_script_path
    if partner_solution_path is not None and partner_solution_path.is_file():
        inputs["partner_solution.py"] = partner_solution_path
    if ensemble_reference_path is not None and ensemble_reference_path.is_file():
        inputs["ensemble_reference_solution.py"] = ensemble_reference_path
    inputs.update({
        "data_sample/" + entry.relative_to(sample_dir).as_posix(): entry
        for entry in sorted(sample_dir.rglob("*"))
        if entry.is_file()
    })
    for name, source in inputs.items():
        destination = path / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)

    text_inputs: dict[str, str] = {"round_brief.md": brief}
    if eda_report_text is not None:
        text_inputs["eda_report.md"] = eda_report_text
    if parent_fold0_ref is not None:
        text_inputs["parent_fold0.json"] = json.dumps(parent_fold0_ref, indent=2)

    for name, content in text_inputs.items():
        (path / name).write_text(content, encoding="utf-8")

    frozen = {name: file_hash(path / name) for name in (*inputs, *text_inputs)}
    for name in frozen:
        (path / name).chmod(0o444)
    return frozen


def capture_sandbox(path: Path, parent: Path, frozen: dict[str, str], output: Path) -> dict:
    allowed_dirs = {"data_sample", "workspace"}
    allowed_dirs.update(
        parent_dir.as_posix()
        for name in frozen
        for parent_dir in Path(name).parents
        if parent_dir != Path(".")
    )
    allowed_files = frozen.keys() | {"workspace/solution.py", "workspace/hypothesis.json"}
    found = set()
    for entry in path.rglob("*"):
        name = entry.relative_to(path).as_posix()
        if "__pycache__" in entry.parts or entry.suffix == ".pyc":
            continue
        if entry.is_symlink() or not (
            (entry.is_dir() and name in allowed_dirs)
            or (entry.is_file() and name in allowed_files)
        ):
            raise ValueError(f"Sandbox file is outside the allowlist: {name}")
        found.add(name)
    if found != allowed_dirs | allowed_files:
        raise ValueError(f"Missing sandbox files: {sorted((allowed_dirs | allowed_files) - found)}")
    for name, checksum in frozen.items():
        if file_hash(path / name) != checksum:
            raise ValueError(f"Sandbox read-only input was changed: {name}")
    solution = path / "workspace" / "solution.py"
    raw_hypothesis = json.loads((path / "workspace" / "hypothesis.json").read_text(encoding="utf-8"))
    hypothesis = validate_hypothesis(raw_hypothesis)
    diff = difflib.unified_diff(
        parent.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True),
        solution.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True),
        fromfile="parent/solution.py",
        tofile="workspace/solution.py",
    )
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(solution, output / "solution.py")
    (output / "hypothesis.json").write_text(json.dumps(hypothesis, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.copyfile(path / "round_brief.md", output / "round_brief.md")
    (output / "proposal.diff").write_text("".join(diff), encoding="utf-8")
    return hypothesis
