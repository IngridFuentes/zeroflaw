"""Save and load agent progress so a crashed scan can resume."""
import hashlib
import json
import os
from pathlib import Path

from google.genai import types

CHECKPOINT_VERSION = 1
CHECKPOINT_DIR = Path(".zeroflaw/checkpoints")


def checkpoint_path(target: str) -> Path:
    """One checkpoint file per scanned folder."""
    key = hashlib.sha256(str(Path(target).resolve()).encode()).hexdigest()[:12]
    return CHECKPOINT_DIR / f"{key}.json"


def fingerprint(*parts: str) -> str:
    """Short ID of the setup (model, prompt, files). If it changes, the old checkpoint is stale."""
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def contents_to_json(contents) -> list[str]:
    return [c.model_dump_json(exclude_none=True) for c in contents]


def contents_from_json(items: list[str]) -> list[types.Content]:
    return [types.Content.model_validate_json(s) for s in items]


def save(path: Path, state: dict) -> None:
    state = {**state, "version": CHECKPOINT_VERSION}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state))
    os.replace(tmp, path)  # atomic: the real file is never half-written


def load(path: Path, fp: str) -> dict | None:
    try:
        state = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None  # missing or broken: start fresh
    if state.get("version") != CHECKPOINT_VERSION or state.get("fingerprint") != fp:
        return None  # old format, or the setup changed
    return state


def clear(path: Path) -> None:
    path.unlink(missing_ok=True)