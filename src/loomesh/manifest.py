"""Verified stage cache and last successful snapshot, scoped to one artifact."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

SCHEMA = 1


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(2**20), b""):
            checksum.update(data)
    return checksum.hexdigest()


def key_for(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_current(root):
    file = root / ".loomesh/current.json"
    if not file.exists():
        return {}
    data = json.loads(file.read_bytes())
    if data.get("schema") != SCHEMA:
        return {}
    return data


def checked_outputs(folder, names):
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


def reusable(root, record, key, names):
    if record.get("key") != key or set(record.get("outputs", {})) != set(names):
        return False
    return all((root / p).is_file() and digest(root / p) == sha for p, sha in record["outputs"].items())


def publish(root, workspace, manifest):
    """Replace compatibility paths individually and publish the snapshot pointer last."""
    for record in manifest["stages"].values():
        if record["cached"]:
            continue
        for name in record["outputs"]:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
                staged = Path(tmp.name)
            try:
                shutil.copyfile(workspace / name, staged)
                os.replace(staged, target)
            finally:
                staged.unlink(missing_ok=True)
    current = root / ".loomesh/current.json"
    staged = workspace / "manifest.json"
    staged.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf8")
    pointer = current.with_suffix(".part")
    shutil.copyfile(staged, pointer)
    os.replace(pointer, current)
