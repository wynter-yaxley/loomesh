"""Public API for the existing scan and photo workflow."""

from __future__ import annotations

import sys
from collections.abc import Collection
from pathlib import Path
from typing import Any

from loomesh.core.contracts import PipelineConfig
from loomesh.workflows.fusion import Plan as Plan
from loomesh.workflows.fusion import Stage as Stage
from loomesh.workflows.fusion import plan_fusion
from loomesh.workflows.paths import ArtifactPaths, resolve_blender
from loomesh.workflows.runner import command as command
from loomesh.workflows.runner import execute as execute
from loomesh.workflows.runner import preview as preview
from loomesh.workflows.runner import run_plan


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
    return Plan(ap, cfg, stages, frozenset(skip), str(python), str(blender or resolve_blender()), force)


def run(task: Plan, *, dry_run: bool = False) -> dict[str, Any] | None:
    """Run a scan fusion plan and publish only a verified snapshot."""
    if dry_run:
        return preview(task)
    return run_plan(task, execute)
