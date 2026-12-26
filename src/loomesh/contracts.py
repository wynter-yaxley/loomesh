"""Validated, serializable user settings. No optional backends are loaded here."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class PipelineConfig:
    lam2: float = 1.0
    lam2_sweep: tuple[float, ...] = ()
    engine: str = "CYCLES"
    samples: int = 24
    decimate_ratio: float = 1.0
    grid_spacing_mm: float = 0.15
    pre_sigma_mm: float = 0.15
    rbf_smoothing: float = 400.0
    rbf_max_mm: float = 3.0

    def __post_init__(self) -> None:
        if self.engine not in {"CYCLES", "BLENDER_EEVEE"}:
            raise ValueError("unsupported render engine")
        if type(self.samples) is not int or self.samples < 1:
            raise ValueError("samples must be a positive integer")
        if not 0 < self.decimate_ratio <= 1:
            raise ValueError("decimate_ratio must be in (0, 1]")
        if any(not isfinite(x) or x <= 0 for x in (self.lam2, *self.lam2_sweep)):
            raise ValueError("lam2 values must be finite and positive")
        object.__setattr__(self, "lam2_sweep", tuple(self.lam2_sweep))
        for field in ("grid_spacing_mm", "pre_sigma_mm", "rbf_smoothing", "rbf_max_mm"):
            value = getattr(self, field)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{field} must be finite and positive")

    @property
    def candidates(self) -> tuple[float, ...]:
        return tuple(dict.fromkeys((self.lam2, *self.lam2_sweep)))
