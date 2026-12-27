"""Public API for the existing scan and photo workflow."""

from __future__ import annotations

import os
import sys
from collections.abc import Collection
from pathlib import Path
from typing import Any

from loomesh.core.contracts import PipelineConfig
from loomesh.workflows.fusion import Plan, plan_fusion
from loomesh.workflows.paths import ArtifactPaths, resolve_blender
from loomesh.workflows.runner import preview, run_plan


def plan(
    artifact_dir: str | Path | None = None,
    *,
    ply: str | Path | None = None,
    dng: str | Path | None = None,
    targets: Collection[str] = ("colored_ply",),
    config: PipelineConfig | None = None,
    skip: Collection[str] = (),
    python: str | Path = sys.executable,
    blender: str | Path | None = None,
    force: bool = False,
) -> Plan:
    """Select only requested dependencies. This function never creates directories."""
    ap = ArtifactPaths(artifact_dir, ply, dng)
    cfg = config or PipelineConfig()
    stages = plan_fusion(ap, cfg, targets, skip)
    # Python stages run from the package parent. Keep relative venv paths and their symlinks.
    interpreter = os.path.abspath(python) if os.path.dirname(python) else str(python)
    return Plan(ap, cfg, stages, frozenset(skip), interpreter, str(blender or resolve_blender()), force)


def run(task: Plan, *, dry_run: bool = False) -> dict[str, Any] | None:
    """Run a scan fusion plan and publish only a verified snapshot."""
    if dry_run:
        return preview(task)
    return run_plan(task)
