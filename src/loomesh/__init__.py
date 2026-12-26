"""LooMesh: cross-modal 3D scan & 16-bit RAW digitization pipeline for embroidery."""

from __future__ import annotations

from .contracts import PipelineConfig
from .paths import ArtifactPaths
from .pipeline import plan, run

__version__ = "0.1.0a1"
__all__ = ["__version__", "ArtifactPaths", "PipelineConfig", "plan", "run"]
