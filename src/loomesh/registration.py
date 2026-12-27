"""Compatibility imports for the original alignment API."""

from loomesh.core.registration.displacement import fit_displacement_rbf as fit_residual
from loomesh.core.registration.displacement import jacobian
from loomesh.core.registration.homography import check_homography, refine_affine, resize_transform
from loomesh.core.registration.homography import estimate_compact_alignment as register_motifs

__all__ = [
    "check_homography",
    "fit_residual",
    "jacobian",
    "refine_affine",
    "register_motifs",
    "resize_transform",
]
