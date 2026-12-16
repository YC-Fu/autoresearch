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
    parent_dev_ref: dict | None = None,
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
    if parent_dev_ref is not None:
        text_inputs["parent_dev_ref.json"] = json.dumps(parent_dev_ref, indent=2)

    for name, content in text_inputs.items():
        (path / name).write_text(content, encoding="utf-8")

    frozen = {name: file_hash(path / name) for name in (*inputs, *text_inputs)}
    for name in frozen:
        (path / name).chmod(0o444)
    return frozen


def _has_symlink_component(root: Path, target: Path) -> bool:
    rel = target.relative_to(root)
    cur = root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            return True
    return False


def capture_sandbox(path: Path, parent: Path, frozen: dict[str, str], output: Path) -> dict:
    """Validate frozen read-only inputs and workspace deliverables, ignoring runtime scratch/caches."""
    for name, checksum in sorted(frozen.items()):
        entry = path / name
        if not entry.exists():
            raise ValueError(f"Missing frozen sandbox file: {name}")
        if _has_symlink_component(path, entry) or not entry.is_file():
            raise ValueError(f"Frozen sandbox path is invalid or symlinked: {name}")
        if file_hash(entry) != checksum:
            raise ValueError(f"Sandbox read-only input was changed: {name}")

    workspace = path / "workspace"
    if not workspace.exists() or workspace.is_symlink() or not workspace.is_dir():
        raise ValueError("Missing or invalid sandbox workspace directory")

    for entry in sorted(workspace.rglob("*")):
        rel = entry.relative_to(path)
        if "__pycache__" in rel.parts or entry.suffix == ".pyc":
            continue
        if entry.is_symlink():
            raise ValueError(f"Symbolic link is not allowed in workspace: {rel.as_posix()}")
        if entry.is_file() and entry.suffix == ".py" and rel.as_posix() != "workspace/solution.py":
            raise ValueError(
                f"Unexpected Python module in workspace (all candidate code must live in workspace/solution.py): "
                f"{rel.as_posix()}"
            )

    solution = workspace / "solution.py"
    hypothesis_path = workspace / "hypothesis.json"
    for required in (solution, hypothesis_path):
        rel_name = required.relative_to(path).as_posix()
        if not required.exists() or required.is_symlink() or not required.is_file():
            raise ValueError(f"Missing sandbox deliverable: {rel_name}")

    raw_hypothesis = json.loads(hypothesis_path.read_text(encoding="utf-8"))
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
