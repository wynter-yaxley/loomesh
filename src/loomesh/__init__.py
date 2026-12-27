"""LooMesh: cross-modal 3D scan & 16-bit RAW digitization pipeline for embroidery."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .core.contracts import PipelineConfig
from .workflows.paths import ArtifactPaths

if TYPE_CHECKING:
    from .pipeline import plan, run


def __getattr__(name: str) -> Any:
    """Import the driver only when callers request the public workflow functions."""
    if name in {"plan", "run"}:
        from .pipeline import plan, run

        return plan if name == "plan" else run
    raise AttributeError(name)


__version__ = "0.1.0a1"
__all__ = ["ArtifactPaths", "PipelineConfig", "__version__", "plan", "run"]
