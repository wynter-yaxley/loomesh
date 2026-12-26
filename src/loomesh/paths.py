"""Shared artifact path resolver for the LooMesh pipeline (stdlib only)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
ENV_ARTIFACT_DIR = "LOOMESH_ARTIFACT_DIR"
ENV_BLENDER_BIN = "BLENDER_BIN"


def resolve_artifact_dir(cli_dir: str | Path | None = None) -> Path:
    if cli_dir is not None and str(cli_dir).strip():
        return Path(cli_dir).resolve()
    env_dir = os.environ.get(ENV_ARTIFACT_DIR)
    if env_dir and env_dir.strip():
        return Path(env_dir).resolve()
    return (Path.cwd() / "artifact").resolve()


def resolve_blender() -> str:
    env_bin = os.environ.get(ENV_BLENDER_BIN)
    if env_bin and env_bin.strip():
        return env_bin.strip()
    return shutil.which("blender") or "blender"


DEFAULT_ARTIFACT_DIR = Path.cwd() / "artifact"
DEFAULT_BLENDER = Path(resolve_blender())


class ArtifactPaths:
    """Standard directory layout for one LooMesh artifact."""

    def __init__(
        self,
        artifact_dir: str | Path | None = None,
        ply_path: str | Path | None = None,
        dng_path: str | Path | None = None,
    ) -> None:
        self.root = resolve_artifact_dir(artifact_dir)
        self.raw = self.root / "raw"
        self.processed = self.root / "processed"
        self.textures = self.processed / "textures"
        self.preview = self.root / "preview"
        self.qa = self.root / "qa"
        self.cache = self.root / "cache"

        if ply_path is not None:
            self.raw_ply = Path(ply_path).resolve()
        else:
            all_plys = sorted(self.raw.glob("*.ply")) if self.raw.is_dir() else []
            non_colored = [p for p in all_plys if not p.stem.endswith("_colored")]
            chosen = non_colored or all_plys
            self.raw_ply = chosen[0] if chosen else (self.raw / "sample.ply")

        if dng_path is not None:
            self.raw_dng = Path(dng_path).resolve()
        else:
            all_dngs = sorted(self.raw.glob("*.dng")) if self.raw.is_dir() else []
            self.raw_dng = all_dngs[0] if all_dngs else (self.raw / "sample.dng")

        self.stem = self.raw_ply.stem

        # Processed 3D assets
        self.colored_ply = self.processed / f"{self.stem}_colored.ply"
        self.flattened_colored_ply = self.processed / f"{self.stem}_flattened_colored.ply"
        self.blend = self.processed / f"{self.stem}.blend"
        self.flattened_blend = self.processed / f"{self.stem}_flattened.blend"

        # Textures
        self.albedo_png = self.textures / "albedo.png"
        self.normal_png = self.textures / "normal.png"
        self.normal_flat_png = self.textures / "normal_flat.png"
        self.roughness_png = self.textures / "roughness.png"

        self.display_normal_png = self.textures / "normal_display.png"
        self.display_normal_flat_png = self.textures / "normal_flat_display.png"
        self.display_albedo_png = self.textures / "albedo_display.png"
        self.illumination_gain = self.cache / "illumination_gain.npy"

        self.web_glb = self.preview / f"{self.stem}_web.glb"
        self.web_flat_glb = self.preview / f"{self.stem}_flattened_web.glb"
        self.web_report = self.qa / "web_glb.json"
        self.web_flat_report = self.qa / "web_glb_flat.json"

        # Previews
        self.glb = self.preview / f"{self.stem}.glb"
        self.flattened_glb = self.preview / f"{self.stem}_flattened.glb"
        self.render_3d_check = self.preview / "render_3d_check.png"
        self.glb_render_check = self.preview / "glb_render_check.png"
        self.flattened_glb_render_check = self.preview / "flattened_glb_render_check.png"

        # QA reports & diagnostics
        self.align_check = self.qa / "align_check.png"
        self.closeup_check = self.qa / "closeup_check.png"
        self.flatten_check = self.qa / "flatten_check.png"
        self.dng_feat_vis = self.qa / "dng_feat_vis.png"
        self.ply_feat_vis = self.qa / "ply_feat_vis.png"
        self.glb_normal_preview = self.qa / "glb_normal_preview.png"
        self.dng_meta = self.qa / "dng_meta.json"
        self.assets_meta = self.qa / "assets_meta.json"
        self.assets_meta_flat = self.qa / "assets_meta_flat.json"
        self.glb_verify_report = self.qa / "glb_verify_report.json"
        self.flattened_glb_verify_report = self.qa / "flattened_glb_verify_report.json"

        # Intermediate cache
        self.dng_srgb = self.cache / "dng_srgb.png"
        self.dng_linear = self.cache / "dng_linear.npy"
        self.dng_feat = self.cache / "dng_feat.npy"
        self.ply_frame = self.cache / "ply_frame.npz"
        self.ply_maps = self.cache / "ply_maps.npz"
        self.coarse_alignment = self.cache / "coarse_alignment.npz"
        self.texture_validity = self.cache / "texture_validity.npz"
        self.alignment_result = self.cache / "alignment_result.npz"
        self.flatten_surface = self.cache / "flatten_surface.npz"
        self.mesh_data = self.cache / "mesh_data.npz"
        self.mesh_data_flat = self.cache / "mesh_data_flat.npz"

    def pbr_textures(self, flat: bool, denoise_cloth: bool, deshadow: bool) -> tuple[Path, Path, Path]:
        """Return only the maps selected by this invocation, regardless of older files."""
        normal = self.normal_flat_png if flat else self.normal_png
        if denoise_cloth:
            normal = self.display_normal_flat_png if flat else self.display_normal_png
        return (self.display_albedo_png if deshadow else self.albedo_png, self.roughness_png, normal)

    def ensure_dirs(self) -> None:
        for d in (self.processed, self.textures, self.preview, self.qa, self.cache):
            d.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    ap = ArtifactPaths()
    print(f"root: {ap.root} (exists={ap.root.exists()})")
    print(f"stem: {ap.stem}")
    for name, val in vars(ap).items():
        if isinstance(val, Path) and name != "root":
            tag = "DIR " if val.is_dir() else "FILE"
            print(f"  {name:<28s} [{tag} exists={val.exists()!s:<5s}] {val}")
