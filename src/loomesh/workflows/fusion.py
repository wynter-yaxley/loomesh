"""Stable step IDs and their scientific responsibilities in scan fusion."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from loomesh.core.contracts import PipelineConfig
from loomesh.workflows.paths import ArtifactPaths


class Operation(NamedTuple):
    label: str
    script: str
    revision: int = 1
    source: str = ""
    blender: bool = False
    ply: str = "raw_ply"
    export: bool = False


# Stage IDs remain stable in caches, standalone commands and historical evidence.
OPERATIONS = {
    "1": Operation("prepare_photo", "step1_decode_dng.py", 3, source="dng", ply=""),
    "2": Operation("prepare_scan", "step2_ply_features.py", 2, source="ply"),
    "3a": Operation("estimate_global_alignment", "step3_align_and_map.py", 5, ply=""),
    "3b": Operation("refine_and_colorize", "step3_finalize_and_map.py", 4),
    "4": Operation("render_scan_preview", "step4_render_3d.py", 3, blender=True, ply="colored_ply"),
    "5a": Operation("bake_surface_assets", "step5_build_glb_assets.py", 4),
    "6a": Operation("flatten_surface", "step6_flatten_cloth.py", 4),
    "display": Operation("prepare_display_textures", "step_display.py"),
    "5b": Operation(
        "export_blender_assets", "step5_pack_and_verify_glb.py", 4, blender=True, export=True
    ),
    "6b": Operation(
        "export_flat_blender_assets", "step6_pack_and_verify_flat_glb.py", 4, blender=True, export=True
    ),
    "5c": Operation("export_web_glb", "step_portable.py", export=True),
    "6c": Operation("export_flat_web_glb", "step_portable.py", export=True),
}


@dataclass(frozen=True)
class Stage:
    name: str
    script: str
    needs: tuple[str, ...]
    outputs: tuple[str, ...]
    flags: tuple[str, ...] = ()
    blender: bool = False
    revision: int = 1

    @property
    def operation(self) -> Operation:
        return OPERATIONS[self.name]


@dataclass(frozen=True)
class Plan:
    paths: ArtifactPaths
    config: PipelineConfig
    stages: tuple[Stage, ...]
    skip: frozenset[str]
    python: str
    blender: str
    force: bool

    @property
    def inputs(self) -> dict[str, Path]:
        return {"ply": self.paths.raw_ply, "dng": self.paths.raw_dng}

    def workspace(self, folder: Path) -> ArtifactPaths:
        return ArtifactPaths(folder, self.paths.raw_ply, self.paths.raw_dng)


def plan_fusion(
    ap: ArtifactPaths, cfg: PipelineConfig, targets: Collection[str], skip: Collection[str]
) -> tuple[Stage, ...]:
    """Select scan and photo dependencies without reading or writing artifacts."""
    wanted = set(targets)
    unknown = wanted - {"colored_ply", "render", "assets", "flatten", "flattened_ply"}
    if unknown:
        raise ValueError(f"unknown targets: {sorted(unknown)}")
    stages = []

    def add(name, needs, outputs, flags=()):
        names = tuple(getattr(ap, k).relative_to(ap.root).as_posix() for k in outputs.split())
        op = OPERATIONS[name]
        stages.append(
            Stage(name, op.script, tuple(needs.split()), names, tuple(flags), op.blender, op.revision)
        )

    add("1", "", "dng_srgb dng_linear dng_feat dng_meta dng_feat_vis")
    add(
        "2",
        "",
        "ply_frame ply_maps ply_feat_vis",
        ["--grid-spacing-mm", str(cfg.grid_spacing_mm), "--pre-sigma-mm", str(cfg.pre_sigma_mm)],
    )
    add("3a", "1 2", "coarse_alignment", ["--coarse-only"])
    add(
        "3b",
        "1 2 3a",
        "alignment_result colored_ply align_check closeup_check",
        [
            "--from-coarse",
            "--rbf-smoothing",
            str(cfg.rbf_smoothing),
            "--rbf-max-mm",
            str(cfg.rbf_max_mm),
        ],
    )
    if "render" in wanted:
        add(
            "4",
            "2 3b",
            "render_3d_check",
            [
                "--engine",
                cfg.engine,
                "--samples",
                str(cfg.samples),
                "--decimate-ratio",
                str(cfg.decimate_ratio),
            ],
        )
    _asset_stages(add, cfg, wanted)
    if set(skip) - {"1", "2", "3a", "3b"}:
        raise ValueError("invalid stage to skip")
    return tuple(stages)


def _asset_stages(add, cfg, wanted):
    if wanted & {"assets", "flatten"}:
        full = "assets" in wanted
        add(
            "5a",
            "1 2 3b",
            "albedo_png roughness_png texture_validity"
            + (" mesh_data normal_png assets_meta glb_normal_preview" if full else ""),
            [] if full else ["--textures-only"],
        )
    if wanted & {"flatten", "flattened_ply"}:
        flags = ["--lam2", str(cfg.lam2)]
        if cfg.lam2_sweep:
            flags.extend(["--lam2-sweep", *map(str, cfg.lam2_sweep)])
        fields = "flattened_colored_ply flatten_surface"
        if "flatten" in wanted:
            fields += " mesh_data_flat normal_flat_png assets_meta_flat flatten_check"
        else:
            flags.append("--ply-only")
        add("6a", "1 2 3b", fields, flags)

    _export_stages(add, cfg, wanted)


def _export_stages(add, cfg, wanted):
    if not wanted & {"assets", "flatten"}:
        if cfg.denoise_cloth or cfg.deshadow or cfg.glb_backend != "blender":
            raise ValueError("display options require --assets or --flatten")
        return
    flags = []
    if cfg.denoise_cloth:
        flags.append("--denoise-cloth")
    if cfg.deshadow:
        flags.append("--deshadow")
    if flags:
        _display_stage(add, cfg, wanted, flags)
    if "assets" in wanted:
        _pack(add, cfg, False, flags)
    if "flatten" in wanted:
        _pack(add, cfg, True, flags)


def _display_stage(add, cfg, wanted, flags):
    deps = "2 5a"
    outputs = []
    options = flags.copy()
    if cfg.deshadow:
        outputs.extend(["display_albedo_png", "illumination_gain"])
    if cfg.denoise_cloth:
        if "assets" in wanted:
            options.append("--regular")
            outputs.append("display_normal_png")
        if "flatten" in wanted:
            options.append("--flat")
            outputs.append("display_normal_flat_png")
            deps += " 6a"
    add("display", deps, " ".join(outputs), options)


def _pack(add, cfg, flat, flags):
    needs = ("5a 6a" if flat else "5a") + (" display" if flags else "")
    if cfg.glb_backend == "python":
        opts = [*flags, "--web-max-texture", str(cfg.web_max_texture)]
        if flat:
            opts.append("--flat")
        outputs = "web_flat_glb web_flat_report" if flat else "web_glb web_report"
        add("6c" if flat else "5c", needs, outputs, opts)
    elif flat:
        add(
            "6b",
            needs,
            "flattened_glb flattened_blend flattened_glb_verify_report flattened_glb_render_check",
            flags,
        )
    else:
        add(
            "5b",
            needs,
            "glb blend glb_verify_report glb_render_check",
            flags,
        )
