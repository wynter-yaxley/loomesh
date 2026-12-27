"""Compatibility imports for loomesh.workflows.paths."""

from pathlib import Path

from loomesh.workflows.paths import (
    DEFAULT_ARTIFACT_DIR as DEFAULT_ARTIFACT_DIR,
)
from loomesh.workflows.paths import (
    DEFAULT_BLENDER as DEFAULT_BLENDER,
)
from loomesh.workflows.paths import (
    ENV_ARTIFACT_DIR as ENV_ARTIFACT_DIR,
)
from loomesh.workflows.paths import (
    ENV_BLENDER_BIN as ENV_BLENDER_BIN,
)
from loomesh.workflows.paths import (
    PACKAGE_DIR as PACKAGE_DIR,
)
from loomesh.workflows.paths import (
    ArtifactPaths as ArtifactPaths,
)
from loomesh.workflows.paths import (
    resolve_artifact_dir as resolve_artifact_dir,
)
from loomesh.workflows.paths import (
    resolve_blender as resolve_blender,
)

if __name__ == "__main__":
    ap = ArtifactPaths()
    print(f"root: {ap.root} (exists={ap.root.exists()})")
    print(f"stem: {ap.stem}")
    for name, val in vars(ap).items():
        if isinstance(val, Path) and name != "root":
            tag = "DIR " if val.is_dir() else "FILE"
            print(f"  {name:<28s} [{tag} exists={val.exists()!s:<5s}] {val}")
