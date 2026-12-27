"""LooMesh: cross-modal 3D scan & 16-bit RAW digitization pipeline for embroidery."""

from __future__ import annotations

from .core.contracts import PipelineConfig
from .pipeline import plan, run
from .workflows.paths import ArtifactPaths

__version__ = "0.1.0a1"
__all__ = ["ArtifactPaths", "PipelineConfig", "__version__", "plan", "run"]
