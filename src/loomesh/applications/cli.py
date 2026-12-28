"""Command-line adapter for the public pipeline plan."""

import argparse
import sys
from pathlib import Path

from loomesh.applications.options import (
    add_export_options,
    add_flatten_options,
    add_projection_options,
    add_rbf_options,
)
from loomesh.core.contracts import PipelineConfig
from loomesh.pipeline import plan, run
from loomesh.workflows.fusion import Plan


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Map a DNG photo to a PLY scan and optionally build assets.",
        epilog="For experimental editable stitches, see loomesh reconstruct --help.",
    )
    p.add_argument(
        "--artifact-dir", type=Path, help="Artifact root (LOOMESH_ARTIFACT_DIR or ./artifact)"
    )
    p.add_argument("--ply", type=Path, help="Override raw PLY")
    p.add_argument("--dng", type=Path, help="Override raw DNG")
    p.add_argument("--python", default=sys.executable, help="Python executable for processing stages")
    p.add_argument("--blender", type=Path, help="Blender executable (BLENDER_BIN or PATH)")
    for flag, help_text in (
        ("render", "Render colored PLY in Blender"),
        ("assets", "Bake and export GLB"),
        ("flatten", "Flatten and export GLB"),
        ("flatten-ply", "Flatten research PLY without Blender"),
    ):
        p.add_argument("--" + flag, action="store_true", help=help_text)
    add_export_options(p)
    add_flatten_options(p)
    add_projection_options(p)
    add_rbf_options(p)
    p.add_argument(
        "--engine",
        default=PipelineConfig.engine,
        choices=["CYCLES", "BLENDER_EEVEE"],
        help="Scan preview renderer",
    )
    p.add_argument(
        "--samples", type=int, default=PipelineConfig.samples, help="Scan preview samples per panel"
    )
    p.add_argument(
        "--decimate-ratio",
        type=float,
        default=PipelineConfig.decimate_ratio,
        help="Scan preview decimation (0,1]",
    )
    p.add_argument(
        "--skip",
        nargs="+",
        choices=("1", "2", "3a", "3b"),
        default=(),
        help="Require verified cache hits for these stage IDs",
    )
    p.add_argument("--force", action="store_true", help="Recompute non-skipped stages")
    p.add_argument("--dry-run", action="store_true", help="Show commands without writing files")
    p.add_argument("--check-paths", action="store_true", help="List all artifact paths without running")
    return p


def from_args(args: argparse.Namespace) -> Plan:
    config = PipelineConfig(
        **{name: getattr(args, name) for name in PipelineConfig.__dataclass_fields__}
    )
    targets = ["colored_ply"] + [k for k in ("render", "assets", "flatten") if getattr(args, k)]
    if args.flatten_ply:
        targets.append("flattened_ply")
    return plan(
        args.artifact_dir,
        ply=args.ply,
        dng=args.dng,
        targets=targets,
        config=config,
        skip=args.skip,
        force=args.force,
        python=args.python,
        blender=args.blender,
    )


def _reconstruct(argv: list[str]) -> None:
    from loomesh.workflows.reconstruction import reconstruct
    from loomesh.workflows.stitch_study import StudyOptions

    p = argparse.ArgumentParser(
        prog="loomesh reconstruct",
        description="Infer editable straight stitches from metric observations (experimental).",
    )
    p.add_argument(
        "source",
        type=Path,
        help="Metric GLB, or with evidence/experimental, PNG, PLY or flattened artifact directory",
    )
    p.add_argument(
        "--method",
        choices=("classic", "evidence", "experimental"),
        default="classic",
        help="Classic GLB (default), R2 evidence, or experimental bundles and layer refinement",
    )
    p.add_argument(
        "--light-frames",
        type=Path,
        nargs=4,
        metavar=("RIGHT", "TOP", "LEFT", "BOTTOM"),
        help="Experimental only: four registered sRGB images for independent axis analysis",
    )
    p.add_argument(
        "--preview-window",
        type=float,
        nargs=4,
        metavar=("X", "Y", "WIDTH", "HEIGHT"),
        help="Experimental only: simulate a local path, center and size in model mm",
    )
    p.add_argument("--mm-per-pixel", type=float, help="Required scale for a rectified PNG only")
    p.add_argument("--output", type=Path, required=True, help="New output directory")
    p.add_argument("--guide", type=Path, help="Optional source-bound NPZ with region hints")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--analysis-only", action="store_true", help="Write arrays and report without Blender"
    )
    mode.add_argument("--blender", type=Path, help="Blender executable (BLENDER_BIN or PATH)")
    args = p.parse_args(argv)
    frames = vars(args).pop("light_frames")
    window = vars(args).pop("preview_window")
    if frames or window:
        args.study = StudyOptions(tuple(frames) if frames else None, tuple(window) if window else None)
    try:
        result = reconstruct(**vars(args))
    except (OSError, ValueError, RuntimeError) as error:
        p.error(str(error))
    print(
        f"Inferred {result['stitches']} stitches in {result['layers']} layers. See {args.output / 'report.json'}"
    )


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["reconstruct"]:
        _reconstruct(argv[1:])
        return
    p = parser()
    args = p.parse_args(argv)
    try:
        task = from_args(args)
        if args.check_paths:
            print(f"stem: {task.paths.stem}")
            for name, path in vars(task.paths).items():
                if isinstance(path, Path):
                    print(f"{name}: {path} (exists={path.exists()})")
            if not args.dry_run:
                return
        result = run(task, dry_run=args.dry_run)
    except (OSError, ValueError, RuntimeError) as error:
        p.error(str(error))
    if result:
        print("=== SUMMARY ===")
        for name, record in result["stages"].items():
            print(f"{name}: {record['elapsed_sec']:.2f}s" + (" (cached)" if record["cached"] else ""))
