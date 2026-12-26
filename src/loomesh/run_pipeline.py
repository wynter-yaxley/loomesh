"""Command-line adapter for the public pipeline plan."""

import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loomesh.contracts import PipelineConfig
from loomesh.options import (
    add_export_options,
    add_flatten_options,
    add_projection_options,
    add_rbf_options,
)
from loomesh.pipeline import Plan, plan, run


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Map a DNG photo to a PLY scan and optionally build assets.")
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
        help="Step 4 renderer",
    )
    p.add_argument(
        "--samples", type=int, default=PipelineConfig.samples, help="Step 4 samples per panel"
    )
    p.add_argument(
        "--decimate-ratio",
        type=float,
        default=PipelineConfig.decimate_ratio,
        help="Step 4 decimation (0,1]",
    )
    for stage in ("1", "2", "3", "3a", "3b"):
        p.add_argument("--skip-step" + stage, action="store_true", help="Require a verified cache hit")
    p.add_argument("--force", action="store_true", help="Recompute non-skipped stages")
    p.add_argument(
        "--dry-run", "--check-paths", action="store_true", help="Show commands without writing files"
    )
    return p


def from_args(args: argparse.Namespace) -> Plan:
    config = PipelineConfig(
        **{name: getattr(args, name) for name in PipelineConfig.__dataclass_fields__}
    )
    targets = ["colored_ply"] + [k for k in ("render", "assets", "flatten") if getattr(args, k)]
    if args.flatten_ply:
        targets.append("flattened_ply")
    skip = {s for s in ("1", "2", "3a", "3b") if getattr(args, "skip_step" + s)}
    if args.skip_step3:
        skip.update(("3a", "3b"))
    return plan(
        args.artifact_dir,
        ply=args.ply,
        dng=args.dng,
        targets=targets,
        config=config,
        skip=skip,
        force=args.force,
        python=args.python,
        blender=args.blender,
    )


def main(argv: list[str] | None = None) -> None:
    p = parser()
    args = p.parse_args(argv)
    try:
        result = run(from_args(args), dry_run=args.dry_run)
    except (OSError, ValueError, RuntimeError) as error:
        p.error(str(error))
    if result:
        print("=== SUMMARY ===")
        for name, record in result["stages"].items():
            print(f"{name}: {record['elapsed_sec']:.2f}s" + (" (cached)" if record["cached"] else ""))


if __name__ == "__main__":
    main()
