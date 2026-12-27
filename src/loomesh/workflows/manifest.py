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

from loomesh.core.files import digest as digest
from loomesh.core.io_ply import atomic_output

SCHEMA = 2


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


def snapshot_matches(snapshot: Path, manifest: dict) -> bool:
    """Cache hits may refresh timings, never a published snapshot's inputs or outputs."""

    def identity(record):
        stages = {
            name: {k: v for k, v in stage.items() if k not in ("cached", "elapsed_sec")}
            for name, stage in record["stages"].items()
        }
        return key_for({**record, "stages": stages})

    path = snapshot / "manifest.json"
    return path.is_file() and identity(json.loads(path.read_bytes())) == identity(manifest)


def publish_hit(root: Path, snapshot: Path, manifest: dict) -> bool:
    """Reuse the original run ID on a verified full hit, with no links or copies of artifacts."""
    current = {**manifest, "run_id": snapshot.name}
    if not snapshot_matches(snapshot, current):
        return False
    with atomic_output(snapshot / "manifest.json", root / ".loomesh/current.json") as staged:
        staged.write_text(json.dumps(current, indent=2, allow_nan=False), encoding="utf8")
    manifest.update(current)
    return True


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
                _replace(root / name, workspace / name, temporary, rollback)

        current = root / ".loomesh/current.json"
        staged = workspace / "manifest.json"
        pointer = workspace / "current.part"
        rollback.callback(staged.unlink, missing_ok=True)
        staged.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf8")
        temporary.callback(pointer.unlink, missing_ok=True)
        shutil.copyfile(staged, pointer)
        os.replace(pointer, current)
        rollback.pop_all()


def _replace(target, source, temporary, rollback):
    target.parent.mkdir(parents=True, exist_ok=True)
    folder = Path(temporary.enter_context(TemporaryDirectory(dir=target.parent)))
    staged, backup = folder / "new", folder / "old"
    shutil.copyfile(source, staged)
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
