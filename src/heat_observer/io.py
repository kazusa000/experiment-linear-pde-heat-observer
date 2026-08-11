"""Safe, deterministic experiment I/O helpers."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import re
import subprocess
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy

WORKSPACE = Path(__file__).resolve().parents[2]


def json_ready(value: Any) -> Any:
    if is_dataclass(value):
        return json_ready(asdict(value))
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, complex):
        return {"real": float(value.real), "imag": float(value.imag)}
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(
            json_ready(value),
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"no rows supplied for {path}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json_ready(row.get(key, "")) for key in fields})


def safe_new_output(path: Path) -> Path:
    resolved = path.resolve()
    output_root = (WORKSPACE / "out").resolve()
    try:
        resolved.relative_to(output_root)
    except ValueError as error:
        raise ValueError(f"output must be below {output_root}") from error
    if resolved.parent != output_root:
        raise ValueError("output must be a direct experiment-specific child of out/")
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-.+", resolved.name) is None:
        raise ValueError("output name must use YYYY-MM-DD-HH-MM-experiment format")
    if resolved.exists():
        raise FileExistsError(f"output directory already exists: {resolved}")
    return resolved


def git_metadata() -> tuple[str, list[str]]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=WORKSPACE,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status_text = subprocess.run(
        ["git", "status", "--short"],
        cwd=WORKSPACE,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return commit, [line for line in status_text.splitlines() if line]


def environment_text() -> str:
    return "\n".join(
        [
            f"platform={platform.platform()}",
            f"python={platform.python_version()}",
            f"python_executable={sys.executable}",
            f"numpy={np.__version__}",
            f"scipy={scipy.__version__}",
            "dtype=float64",
            "device=cpu",
        ]
    ) + "\n"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
