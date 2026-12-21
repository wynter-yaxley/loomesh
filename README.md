# LooMesh

*Where the loom meets the mesh.*

LooMesh is an open-source digitization pipeline that fuses industrial **3D geometry scans (`.ply`)** with **16-bit RAW photography (`.dng`)** to produce high-fidelity colored meshes, wrinkle-flattened research surfaces, and lightweight PBR GLB / `.blend` assets for embroidery and textile heritage.

> **中文简介**：LooMesh 是一套面向刺绣与织物遗产的跨模态 3D 数字化开源管线，将工业级三维白模扫描（`.ply`）与 16-bit RAW 实拍图（`.dng`）精确配准融合，通过遮罩双调和底布展平在消除宏观褶皱的同时保留微观针法浮雕，并一键导出科研级彩色 PLY 与轻量化 PBR GLB / `.blend` 资产。

![Flattened GLB Cycles render showcase](docs/assets/flattened_glb_render.jpg)

## Key Features

- **Cross-modal 3D + 16-bit RAW fusion** — Decodes linear DNG RAW data with flat-field correction, white balance, and color management (`sRGB`), then maps sharp true-color embroidery detail onto high-density industrial `.ply` geometry.
- **Wrinkle-resistant high-frequency normal alignment** — Extracts band-pass normal and height relief cues from the 3D scan to suppress macroscopic cloth folds, aligning geometry and photography via coarse homography, ECC refinement, and strongly regularized RBF warping.
- **Masked biharmonic cloth flattening** — Fits a weighted biharmonic TPS surface strictly over non-embroidered cloth anchors, flattening macro wrinkles while preserving micro stitch relief:
  - Cloth height `std`: **1.725 mm → 0.019 mm** (~88.7× reduction)
  - Cloth `p99–p1`: **7.986 mm → 0.107 mm** (~74.4× reduction)
- **Research & web-ready asset export** — Outputs colored and flattened `.ply` point clouds for archival measurement alongside baked PBR textures (`albedo`, `normal`, `roughness`), packed `.blend` scenes, and verified `.glb` previews via headless Blender.

## Visual QA Showcase

### Sub-millimeter Alignment (Homography vs. Regularized RBF)

![Closeup alignment comparison](docs/assets/closeup_alignment.jpg)

### Cloth Flattening Diagnostics

![Cloth flattening QA diagnostics](docs/assets/flatten_qa.jpg)

## Installation

Requires **Python ≥ 3.10**. Headless **Blender** (accessible on `PATH` or via `BLENDER_BIN`) is optional and only required for `--render`, `--assets`, and `--flatten` Blender verification/export steps.

```bash
git clone https://github.com/wynter-yaxley/loomesh.git
cd loomesh
pip install -e .
```

## Quick Start

Place one geometry scan (`.ply`) and one RAW photograph (`.dng`) inside an artifact directory's `raw/` subfolder, then run the pipeline:

```bash
# Check resolved paths and commands without executing
loomesh --artifact-dir ./artifact --render --assets --flatten --dry-run

# Run core DNG-to-PLY color mapping (Steps 1–3)
loomesh --artifact-dir ./artifact

# Run full pipeline including Blender QA render, GLB export, and cloth flattening (Steps 1–6)
loomesh --artifact-dir ./artifact --render --assets --flatten
```

Environment variable overrides:

- `LOOMESH_ARTIFACT_DIR` — Default artifact root directory (defaults to `./artifact` in the current working directory).
- `BLENDER_BIN` — Path to the Blender executable (falls back to `blender` on `PATH`).

## Artifact Directory Layout

`ArtifactPaths` automatically discovers the first non-`*_colored.ply` and `.dng` inside `raw/` (falling back to `sample.ply` / `sample.dng` when empty).

```text
artifact/
├── raw/            # Input industrial 3D scan (*.ply) and 16-bit RAW image (*.dng)
├── processed/      # Colored & flattened PLY, packed .blend, and textures/
│   └── textures/   # albedo.png, normal.png, normal_flat.png, roughness.png
├── preview/        # Exported .glb models and Blender Cycles QA renders
├── qa/             # Alignment closeups, flatten diagnostics, and JSON reports
└── cache/          # Intermediate numpy/image maps for fast step re-runs
```

## Pipeline Stages

| Step | Script | Description |
| :--- | :--- | :--- |
| 1 | `step1_decode_dng.py` | Decode DNG to flat-field sRGB and extract embroidery feature map |
| 2 | `step2_ply_features.py` | Project PLY scan to local frame and compute band-pass height/normal relief |
| 3a | `step3_align_and_map.py` | Global coarse search (flip × 360° × scale) and multi-scale ECC homography refinement |
| 3b | `step3_finalize_and_map.py` | Sparse-block NCC + strongly regularized RBF warp and full-resolution PLY color mapping |
| 4 | `step4_render_3d.py` | Headless Blender Cycles/EEVEE 2×2 QA render of the colored PLY |
| 5a | `step5_build_glb_assets.py` | Bake supersampled albedo, tangent normal, roughness maps, and mesh data |
| 5b | `step5_pack_and_verify_glb.py` | Build PBR mesh in Blender, export `.glb` / `.blend`, and re-import QA check |
| 6a | `step6_flatten_cloth.py` | Weighted biharmonic cloth flattening with stitch relief preservation |
| 6b | `step6_pack_and_verify_flat_glb.py` | Export and verify flattened `.glb` / `.blend` in Blender |

## Roadmap

- [ ] Generalize embroidery segmentation thresholds to dark and high-contrast fabrics.
- [ ] Add pure-Python `.glb` export backend to remove Blender as a hard export dependency.
- [ ] Optional `[ai]` extra (`pip install -e ".[ai]"`) for Transformer-based stitch classification and intrinsic de-shadowing.

## License

Released under the [MIT License](LICENSE).
