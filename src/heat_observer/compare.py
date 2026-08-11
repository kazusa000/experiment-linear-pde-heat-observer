"""Compare two heat-observer runs for exact deterministic reproducibility."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .io import WORKSPACE, sha256, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--report", type=Path)
    return parser.parse_args()


def _run_directory(path: Path) -> Path:
    resolved = path.resolve()
    output_root = (WORKSPACE / "out").resolve()
    try:
        resolved.relative_to(output_root)
    except ValueError as error:
        raise ValueError(f"run directory must be below {output_root}") from error
    if not resolved.is_dir():
        raise FileNotFoundError(resolved)
    return resolved


def compare_runs(first: Path, second: Path) -> dict[str, object]:
    left = _run_directory(first)
    right = _run_directory(second)
    if left == right:
        raise ValueError("reproducibility comparison requires two different run directories")
    left_config_path = left / "config.json"
    right_config_path = right / "config.json"
    left_config = json.loads(left_config_path.read_text(encoding="utf-8"))
    right_config = json.loads(right_config_path.read_text(encoding="utf-8"))
    configured_files = [str(value) for value in left_config["reproducibility"]["deterministic_files"]]
    config_match = sha256(left_config_path) == sha256(right_config_path)
    if right_config["reproducibility"]["deterministic_files"] != configured_files:
        config_match = False

    if bool(left_config["reproducibility"].get("include_training_run_tree", False)):
        left_tree = {
            str(path.relative_to(left))
            for path in (left / "runs").rglob("*")
            if path.is_file() and path.suffix in {".csv", ".json"}
        }
        right_tree = {
            str(path.relative_to(right))
            for path in (right / "runs").rglob("*")
            if path.is_file() and path.suffix in {".csv", ".json"}
        }
        configured_files.extend(sorted(left_tree | right_tree))
    configured_files = list(dict.fromkeys(configured_files))

    records: list[dict[str, object]] = []
    for relative in configured_files:
        relative_path = Path(relative)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"unsafe configured comparison path: {relative!r}")
        left_file = (left / relative_path).resolve()
        right_file = (right / relative_path).resolve()
        try:
            left_file.relative_to(left)
            right_file.relative_to(right)
        except ValueError as error:
            raise ValueError(f"comparison path escapes a run directory: {relative!r}") from error
        left_exists = left_file.is_file()
        right_exists = right_file.is_file()
        left_hash = sha256(left_file) if left_exists else None
        right_hash = sha256(right_file) if right_exists else None
        records.append(
            {
                "path": str(relative),
                "first_exists": left_exists,
                "second_exists": right_exists,
                "first_sha256": left_hash,
                "second_sha256": right_hash,
                "exact_match": left_exists and right_exists and left_hash == right_hash,
            }
        )
    left_metadata = json.loads((left / "metadata.json").read_text(encoding="utf-8"))
    right_metadata = json.loads((right / "metadata.json").read_text(encoding="utf-8"))
    git_commit_match = left_metadata.get("git_commit") == right_metadata.get("git_commit")
    exact_match = bool(
        config_match
        and git_commit_match
        and records
        and all(row["exact_match"] for row in records)
    )
    return {
        "comparison": "sha256_exact",
        "first": str(left),
        "second": str(right),
        "config_match": config_match,
        "git_commit_match": git_commit_match,
        "files": records,
        "exact_match": exact_match,
        "verdict": "reproduced_exactly" if exact_match else "mismatch",
    }


def main() -> int:
    args = parse_args()
    result = compare_runs(args.first, args.second)
    if args.report is not None:
        report = args.report.resolve()
        output_root = (WORKSPACE / "out").resolve()
        try:
            report.relative_to(output_root)
        except ValueError as error:
            raise ValueError(f"report must be below {output_root}") from error
        if report.exists():
            raise FileExistsError(f"comparison report already exists: {report}")
        if report.suffix.lower() != ".json":
            raise ValueError("comparison report must be a new .json file")
        report.parent.mkdir(parents=True, exist_ok=True)
        write_json(report, result)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if bool(result["exact_match"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
