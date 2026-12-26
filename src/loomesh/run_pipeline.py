"""One-click serial pipeline runner for LooMesh DNG-to-PLY color mapping."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

try:
    from .paths import ArtifactPaths, ENV_ARTIFACT_DIR, ENV_BLENDER_BIN, resolve_blender
except ImportError:
    sys.path.insert(0, str(SCRIPT_DIR))
    from paths import ArtifactPaths, ENV_ARTIFACT_DIR, ENV_BLENDER_BIN, resolve_blender


def format_cmd(cmd: list[str]) -> str:
    return " ".join(f'"{c}"' if " " in c else c for c in cmd)


def locate_blender(candidate: Path) -> str | None:
    if candidate.is_file():
        return str(candidate)
    return shutil.which(str(candidate))


def run_cmd(label: str, cmd: list[str], cwd: Path, dry_run: bool = False) -> float:
    print(f"\n=== [{label}] ===")
    print("CMD:", format_cmd(cmd))
    if dry_run:
        return 0.0
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(cwd))
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        raise SystemExit(f"[{label}] FAILED with exit code {res.returncode} after {dt:.2f}s")
    print(f"=== [{label}] DONE in {dt:.2f}s ===")
    return dt


def main() -> None:
    default_artifact = Path.cwd() / "artifact"
    default_blender = Path(
        os.environ.get(ENV_BLENDER_BIN) or shutil.which("blender") or resolve_blender()
    )

    p = argparse.ArgumentParser(description="Run LooMesh DNG-to-PLY color mapping pipeline")
    p.add_argument(
        "--artifact-dir",
        type=Path,
        default=None,
        help=f"Artifact root dir (default: env {ENV_ARTIFACT_DIR} or {default_artifact})",
    )
    p.add_argument("--dng", type=Path, default=None, help="Optional override for input DNG file")
    p.add_argument(
        "--ply", type=Path, default=None, help="Optional override for input geometry PLY file"
    )
    p.add_argument("--python", default=sys.executable, help="Python executable for non-Blender steps")
    p.add_argument(
        "--blender",
        type=Path,
        default=default_blender,
        help=f"Blender executable (default: env {ENV_BLENDER_BIN} or 'blender' on PATH)",
    )
    p.add_argument("--render", action="store_true", help="Also run step4_render_3d.py in Blender")
    p.add_argument(
        "--assets", action="store_true", help="Also run step5 GLB export and Blender QA verification"
    )
    p.add_argument(
        "--flatten",
        action="store_true",
        help="Also run step6 cloth flattening, GLB export, and Blender QA render",
    )
    p.add_argument("--engine", default="CYCLES", choices=["CYCLES", "BLENDER_EEVEE"])
    p.add_argument("--samples", type=int, default=24, help="Blender render samples per panel")
    p.add_argument("--decimate-ratio", type=float, default=1.0, help="Optional Blender decimate ratio")
    p.add_argument("--skip-step1", action="store_true")
    p.add_argument("--skip-step2", action="store_true")
    p.add_argument(
        "--skip-step3",
        action="store_true",
        help="Skip both step3_align_and_map and step3_finalize_and_map",
    )
    p.add_argument("--skip-step3a", action="store_true", help="Skip step3_align_and_map.py")
    p.add_argument("--skip-step3b", action="store_true", help="Skip step3_finalize_and_map.py")
    p.add_argument(
        "--dry-run",
        "--check-paths",
        dest="dry_run",
        action="store_true",
        help="Print resolved paths and commands without executing",
    )
    args = p.parse_args()

    ap = ArtifactPaths(args.artifact_dir, ply_path=args.ply, dng_path=args.dng)
    blender_bin = locate_blender(args.blender)

    if not args.dry_run:
        ap.ensure_dirs()
    else:
        print("=== PATH CHECK (DRY RUN) ===")
        print(f"  artifact_dir: {ap.root} (exists={ap.root.exists()})")
        print(f"  stem:         {ap.stem}")
        print(f"  raw_dng:      {ap.raw_dng} (exists={ap.raw_dng.exists()})")
        print(f"  raw_ply:      {ap.raw_ply} (exists={ap.raw_ply.exists()})")
        print(f"  colored_ply:  {ap.colored_ply} (exists={ap.colored_ply.exists()})")
        print(f"  glb:          {ap.glb} (exists={ap.glb.exists()})")
        print(f"  flat_ply:     {ap.flattened_colored_ply} (exists={ap.flattened_colored_ply.exists()})")
        print(f"  flat_glb:     {ap.flattened_glb} (exists={ap.flattened_glb.exists()})")
        print(f"  blender:      {blender_bin or args.blender} (exists={blender_bin is not None})")

    common = ["--artifact-dir", str(ap.root)]
    ply_arg = ["--ply", str(ap.raw_ply)] if args.ply is not None else []
    dng_arg = ["--dng", str(ap.raw_dng)] if args.dng is not None else []

    timings: list[tuple[str, float]] = []
    t_all = time.perf_counter()

    steps = [
        ("Step 1: Decode DNG", args.skip_step1, SCRIPT_DIR / "step1_decode_dng.py", [*common, *dng_arg]),
        (
            "Step 2: PLY Features",
            args.skip_step2,
            SCRIPT_DIR / "step2_ply_features.py",
            [*common, *ply_arg],
        ),
        (
            "Step 3a: Align (Coarse+ECC)",
            args.skip_step3 or args.skip_step3a,
            SCRIPT_DIR / "step3_align_and_map.py",
            common,
        ),
        (
            "Step 3b: Finalize & Map PLY",
            args.skip_step3 or args.skip_step3b,
            SCRIPT_DIR / "step3_finalize_and_map.py",
            [*common, *ply_arg],
        ),
    ]

    for label, skip, script, extra in steps:
        if skip:
            print(f"\n=== [{label}] SKIPPED ===")
            continue
        if not script.exists():
            raise SystemExit(f"Missing script: {script}")
        dt = run_cmd(label, [args.python, str(script), *extra], cwd=SCRIPT_DIR, dry_run=args.dry_run)
        timings.append((label, dt))

    blender_cmd_bin = blender_bin or str(args.blender)

    if args.render:
        step4 = SCRIPT_DIR / "step4_render_3d.py"
        if not step4.exists():
            raise SystemExit(f"Missing script: {step4}")
        if not args.dry_run and blender_bin is None:
            raise SystemExit(f"Blender executable not found: {args.blender}")
        cmd = [
            blender_cmd_bin,
            "--background",
            "--python",
            str(step4),
            "--",
            *common,
            "--ply",
            str(ap.colored_ply),
            "--frame",
            str(ap.ply_frame),
            "--maps",
            str(ap.ply_maps),
            "--out",
            str(ap.render_3d_check),
            "--engine",
            args.engine,
            "--samples",
            str(args.samples),
            "--decimate-ratio",
            str(args.decimate_ratio),
        ]
        dt = run_cmd("Step 4: Blender 3D QA Render", cmd, cwd=SCRIPT_DIR, dry_run=args.dry_run)
        timings.append(("Step 4: Blender 3D QA Render", dt))

    if args.assets:
        step5a = SCRIPT_DIR / "step5_build_glb_assets.py"
        step5b = SCRIPT_DIR / "step5_pack_and_verify_glb.py"
        if not step5a.exists() or not step5b.exists():
            raise SystemExit(f"Missing step5 scripts in {SCRIPT_DIR}")
        if not args.dry_run and blender_bin is None:
            raise SystemExit(f"Blender executable not found: {args.blender}")
        dt5a = run_cmd(
            "Step 5a: Build GLB Assets",
            [args.python, str(step5a), *common, *ply_arg],
            cwd=SCRIPT_DIR,
            dry_run=args.dry_run,
        )
        timings.append(("Step 5a: Build GLB Assets", dt5a))
        cmd5b = [blender_cmd_bin, "--background", "--python", str(step5b), "--", *common]
        dt5b = run_cmd("Step 5b: Pack & Verify GLB", cmd5b, cwd=SCRIPT_DIR, dry_run=args.dry_run)
        timings.append(("Step 5b: Pack & Verify GLB", dt5b))

    if args.flatten:
        step6a = SCRIPT_DIR / "step6_flatten_cloth.py"
        step6b = SCRIPT_DIR / "step6_pack_and_verify_flat_glb.py"
        if not step6a.exists() or not step6b.exists():
            raise SystemExit(f"Missing step6 scripts in {SCRIPT_DIR}")
        if not args.dry_run and blender_bin is None:
            raise SystemExit(f"Blender executable not found: {args.blender}")
        dt6a = run_cmd(
            "Step 6a: Flatten Cloth & Build Assets",
            [args.python, str(step6a), *common],
            cwd=SCRIPT_DIR,
            dry_run=args.dry_run,
        )
        timings.append(("Step 6a: Flatten Cloth & Build Assets", dt6a))
        cmd6b = [blender_cmd_bin, "--background", "--python", str(step6b), "--", *common]
        dt6b = run_cmd(
            "Step 6b: Pack & Verify Flattened GLB", cmd6b, cwd=SCRIPT_DIR, dry_run=args.dry_run
        )
        timings.append(("Step 6b: Pack & Verify Flattened GLB", dt6b))

    print("\n=== SUMMARY ===")
    for label, dt in timings:
        print(f"  {label:<38s} {dt:7.2f}s")
    print(f"  {'TOTAL':<38s} {time.perf_counter() - t_all:7.2f}s")


if __name__ == "__main__":
    main()
