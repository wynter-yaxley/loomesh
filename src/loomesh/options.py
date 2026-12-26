"""Argparse adapters shared by CLI and independent stages."""

from argparse import ArgumentParser
from typing import TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from .contracts import PipelineConfig as PipelineConfig
else:
    from contracts import PipelineConfig as PipelineConfig


def add_projection_options(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--grid-spacing-mm",
        type=float,
        default=PipelineConfig.grid_spacing_mm,
        help="PLY raster spacing (mm)",
    )
    parser.add_argument(
        "--pre-sigma-mm",
        type=float,
        default=PipelineConfig.pre_sigma_mm,
        help="Relief pre-filter sigma (mm)",
    )


def add_rbf_options(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--rbf-smoothing",
        type=float,
        default=PipelineConfig.rbf_smoothing,
        help="RBF smoothing coefficient",
    )
    parser.add_argument(
        "--rbf-max-mm",
        type=float,
        default=PipelineConfig.rbf_max_mm,
        help="Maximum local displacement (mm)",
    )


def add_flatten_options(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--lam2",
        type=float,
        default=PipelineConfig.lam2,
        help="Positive TPS smoothing coefficient (default: 1.0)",
    )
    parser.add_argument(
        "--lam2-sweep",
        type=float,
        nargs="+",
        default=(),
        metavar="VALUE",
        help="Additional positive TPS coefficients to evaluate",
    )


def add_display_options(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--denoise-cloth",
        action="store_true",
        default=PipelineConfig.denoise_cloth,
        help="Derive cloth-only normal maps with stitch protection",
    )
    parser.add_argument(
        "--deshadow",
        action="store_true",
        default=PipelineConfig.deshadow,
        help="Correct low-frequency illumination in a separate display albedo",
    )


def add_texture_limit(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--web-max-texture",
        type=int,
        default=PipelineConfig.web_max_texture,
        help="Longest embedded texture edge in pixels (Python GLB only, 0 preserves full size)",
    )


def add_export_options(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--glb-backend",
        choices=("blender", "python"),
        default=PipelineConfig.glb_backend,
        help="Pack --assets or --flatten with Blender (default) or Python (GLB only)",
    )
    add_display_options(parser)
    add_texture_limit(parser)
