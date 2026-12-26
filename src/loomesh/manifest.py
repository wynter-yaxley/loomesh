"""Verified stage cache and last successful snapshot, scoped to one artifact."""

import hashlib
import json
import os
import shutil
from collections.abc import Iterable
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

SCHEMA = 1


def digest(path: Path | str) -> str:
    checksum = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(2**20), b""):
            checksum.update(data)
    return checksum.hexdigest()


def key_for(data: object) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_current(root: Path) -> dict[str, Any]:
    file = root / ".loomesh/current.json"
    if not file.exists():
        return {}
    data = json.loads(file.read_bytes())
    if data.get("schema") != SCHEMA:
        return {}
    return data


def checked_outputs(folder: Path, names: Iterable[str]) -> dict[str, str]:
    outputs = {}
    for name in names:
        file = folder / name
        if not file.is_file() or file.stat().st_size == 0:
            raise RuntimeError(f"missing or empty output: {name}")
        if file.suffix == ".json":
            obj = json.loads(file.read_bytes())
            if not isinstance(obj, dict) or not obj:
                raise ValueError(f"invalid report: {name}")
        outputs[name] = digest(file)
    return outputs


def reusable(root: Path, record: dict[str, Any], key: str, names: Iterable[str]) -> bool:
    if record.get("key") != key or set(record.get("outputs", {})) != set(names):
        return False
    return all((root / p).is_file() and digest(root / p) == sha for p, sha in record["outputs"].items())


def publish(root: Path, workspace: Path, manifest: dict[str, Any]) -> None:
    """Commit the pointer last. Roll back individual replacements on a reported failure."""
    with ExitStack() as temporary, ExitStack() as rollback:
        for record in manifest["stages"].values():
            if record["cached"]:
                continue
            for name in record["outputs"]:
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                folder = Path(temporary.enter_context(TemporaryDirectory(dir=target.parent)))
                staged, backup = folder / "new", folder / "old"
                shutil.copyfile(workspace / name, staged)
                existed = target.exists()
                if existed:
                    try:
                        os.link(target, backup)
                    except OSError:
                        shutil.copy2(target, backup)
                os.replace(staged, target)
                if existed:
                    rollback.callback(os.replace, backup, target)
                else:
                    rollback.callback(target.unlink, missing_ok=True)

        current = root / ".loomesh/current.json"
        staged = workspace / "manifest.json"
        pointer = workspace / "current.part"
        rollback.callback(staged.unlink, missing_ok=True)
        staged.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf8")
        temporary.callback(pointer.unlink, missing_ok=True)
        shutil.copyfile(staged, pointer)
        os.replace(pointer, current)
        rollback.pop_all()
