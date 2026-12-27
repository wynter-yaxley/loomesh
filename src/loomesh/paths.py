"""Compatibility imports for loomesh.workflows.paths."""

from pathlib import Path

from loomesh.workflows.paths import (
    DEFAULT_ARTIFACT_DIR,
    DEFAULT_BLENDER,
    ENV_ARTIFACT_DIR,
    ENV_BLENDER_BIN,
    PACKAGE_DIR,
    ArtifactPaths,
    resolve_artifact_dir,
    resolve_blender,
)

__all__ = [
    "DEFAULT_ARTIFACT_DIR",
    "DEFAULT_BLENDER",
    "ENV_ARTIFACT_DIR",
    "ENV_BLENDER_BIN",
    "PACKAGE_DIR",
    "ArtifactPaths",
    "resolve_artifact_dir",
    "resolve_blender",
]

if __name__ == "__main__":
    ap = ArtifactPaths()
    print(f"root: {ap.root} (exists={ap.root.exists()})")
    print(f"stem: {ap.stem}")
    for name, val in vars(ap).items():
        if isinstance(val, Path) and name != "root":
            tag = "DIR " if val.is_dir() else "FILE"
            print(f"  {name:<28s} [{tag} exists={val.exists()!s:<5s}] {val}")
