<h1 align="center">LooMesh</h1>

<p align="center"><em>Where the loom meets the mesh.</em></p>

<p align="center">English | <a href="README.zh-CN.md">简体中文</a></p>

LooMesh is an open-source Python library and CLI for digitizing Suzhou embroidery and other textiles. It aligns 3D scans with RAW photographs to create full-color models for research, editing and online exhibitions.

![Four Cycles views of the flattened GLB](docs/assets/flattened_glb_render.jpg)

## Key Features

- **Color mapping** — Develop 16-bit RAW photographs (`.dng`) and map their colors onto uncolored industrial scans (`.ply`).
- **Cross-modal registration** — Extract stitch detail from surface normals and relative heights, then align the photograph and mesh using global search, multiscale ECC and regularized local RBF corrections.
- **Cloth flattening** — Fit a biharmonic surface to cloth samples outside the embroidery mask to reduce broad wrinkles while retaining stitch relief. The following measurements describe the example shown below.
  - Cloth height `std`: **1.725 mm → 0.019 mm** (~88.7× reduction)
  - Cloth `p99–p1`: **7.986 mm → 0.107 mm** (~74.4× reduction)
- **Archival and display assets** — Save the original and flattened colored surfaces as separate `.ply` files. Export textured PBR `.glb` assets in Python, or use Blender to package `.blend` scenes and render the reimported GLB for verification.
- **[Editable stitch reconstruction](docs/stitch-reconstruction.md) (experimental)** — Infer straight stitches, variable widths and crossing orders from a flattened LooMesh GLB. Edit the resulting curves by layer in Blender and review unresolved crossings.

## Visual QA Showcase

### Cross-modal Alignment (Homography vs. Regularized RBF)

![Closeup alignment comparison](docs/assets/closeup_alignment.jpg)

### Cloth Flattening Diagnostics

![Cloth flattening QA diagnostics](docs/assets/flatten_qa.jpg)

## Installation

Requires **Python ≥ 3.10**. Preview rendering, the default asset backend and `.blend` output from stitch reconstruction require **Blender** on `PATH` or via `BLENDER_BIN`. Color mapping, research flattening, Python GLB export and `reconstruct --analysis-only` run without Blender.

The [minimum dependency set](ci/minimum.txt) is exercised in CI. An alternate `--python` must have the same LooMesh sources installed. It runs in isolated mode.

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

`ArtifactPaths` selects a single eligible PLY and DNG in `raw/`, preferring non-colored scans. If several candidates remain, specify `--ply` or `--dng` for that input. Empty directories use `sample.ply` and `sample.dng` for planning.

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

[Architecture and module map](docs/architecture.md) · [Validation](docs/testing.md)

`loomesh` and `python -m loomesh` share one CLI. After updating an editable checkout, run `python -m pip install -e .` to refresh the console command. Use `--check-paths` to list all input and output paths or `--dry-run` to preview commands. Neither writes files.

Stage IDs identify manifest and experiment records. To run a single [stage](src/loomesh/applications/stages/), try `python -m loomesh.applications.stages.prepare_scan --artifact-dir ./artifact`. For Blender, use the command printed by the dry run. Run individual stages in a separate directory because they do not publish workflow snapshots.

| Stage ID | Module | Description |
| :--- | :--- | :--- |
| 1 | `prepare_photo` | Decode DNG to flat-field sRGB and extract embroidery feature map |
| 2 | `prepare_scan` | Project PLY scan to local frame and compute band-pass height/normal relief |
| 3a | `estimate_global_alignment` | Global coarse search (flip × 360° × scale) and multi-scale ECC homography refinement |
| 3b | `refine_and_colorize` | Sparse-block NCC + strongly regularized RBF warp and full-resolution PLY color mapping |
| 4 | `render_scan_preview` | Headless Blender Cycles/EEVEE 2×2 QA render of the colored PLY |
| 5a | `bake_surface_assets` | Bake supersampled albedo, tangent normal, roughness maps, and mesh data |
| 5b | `export_blender_assets` | Build PBR mesh in Blender, export `.glb` / `.blend`, and re-import QA check |
| 6a | `flatten_surface` | Weighted biharmonic cloth flattening with stitch relief preservation |
| 6b | `export_blender_assets` | Export and verify flattened `.glb` / `.blend` in Blender |
| display | `prepare_display_textures` | Optionally denoise cloth normals and compensate for low-frequency illumination |
| 5c / 6c | `export_web_glb` | Export the original or flattened GLB in Python |

## Display textures and Blender-free export

```sh
loomesh --artifact-dir ./artifact --assets --flatten --glb-backend python --denoise-cloth --deshadow
```

Use `--assets` for the original mesh, `--flatten` for the flattened mesh, or both. Python writes self-contained `preview/*_web.glb` and `preview/*_flattened_web.glb` without a blend file or Blender renders. Omit `--glb-backend python` to use the same display maps in Blender.

Both corrections are opt-in and preserve the original bakes, decoded image and research PLYs. Illumination estimation can confuse slow dye variations with shadows. Use `--web-max-texture 1024` to limit embedded textures while retaining the mesh. See `qa/web_glb*.json` for texture resampling errors and file size.

## Editable stitches (experimental)

```sh
loomesh reconstruct flat.glb --output study
loomesh reconstruct flat.glb --method evidence --output study-r2
loomesh reconstruct flat.glb --method experimental --output study-layers
loomesh reconstruct rectified.png --method evidence --mm-per-pixel 0.1 --analysis-only --output photo
```

Open `study/stitches.blend` to edit individual straight splines. The source mesh is packed as a hidden reference. Use a new output directory for each run. Select Blender with `--blender PATH` or `BLENDER_BIN`, or use `--analysis-only` to write arrays and a report without Blender. An optional `--guide FILE.npz` supplies source-bound regions and orientation hints.

`--method classic` (default) expects a single regular metric UV chart and embedded LooMesh textures. `--method evidence` adds local bundle profiles, boundary ownership, density-guided placement and per-stitch contact lists. It also accepts a rectified PNG with known scale (`--mm-per-pixel`), a millimetre PLY with normals or a completed flattened artifact directory. Only GLB embeds a reference mesh. In Python, pass `method="evidence"` and, for PNG only, `mm_per_pixel`. Stitch endpoints, widths and crossing orders are hypotheses. See the [input contract](docs/stitch-reconstruction.md) and [references](docs/references.md).

The evidence and experimental methods separate generated fills, direction-supported strokes and profile-supported strokes in Blender and in the saved arrays. These labels indicate local evidence. All needle holes remain inferred.

Choose `--method experimental` for visible ridge spans, local arrangement descriptors and constrained layer refinement. Use `--light-frames RIGHT TOP LEFT BOTTOM` with four registered sRGB images to estimate independent texture axes. Use `--preview-window X Y WIDTH HEIGHT` for a simulated path in a small window centered at X, Y in model millimetres. Neither option changes the fitted stitches. Visible ends may be occlusions. The preview cannot drive a machine. See [study outputs and Python options](docs/stitch-reconstruction.md#experimental).

## Reproducible runs

Use `loomesh --artifact-dir ./artifact --flatten-ply --lam2 4` for a research PLY without Blender.

The decoder saves linear sRGB as float32 in `cache/dng_linear.npy` (12 bytes per pixel). PLY colors and albedo use 8-bit sRGB. Check `qa/dng_meta.json` for calibration status. In `cache/alignment_result.npz`, `vertex_valid` follows the original PLY vertex order. A false value means the zero RGB triplet is a placeholder. See the [measurement and fallback rules](docs/engineering.md) and [synthetic validation scope](docs/testing.md).

After the module migration, run once without `--skip` to rebuild cached stages under manifest schema 2. Later, `--skip 3a 3b` requires verified cache hits for both alignment stages. A full verified hit reuses the original snapshot. When evaluating heights from `cache/ply_maps.npz`, use `measured_mask & valid_mask`. Interpolated cells can support feature extraction but cannot establish a measured stitch height.
`--flatten` builds its required textures even without `--assets`. Set `--ply` and `--dng` for explicit sources.
Use `--force` to recompute. A skipped stage requires verified upstream data and outputs.
The last successful run is recorded in `.loomesh/current.json` inside the artifact. Keep the private snapshots out of Git.

| Option | Default | Scope |
|---|---|---|
| `--lam2` | `1.0` | Positive finite TPS coefficient |
| `--grid-spacing-mm` | `0.15` | PLY raster spacing in mm |
| `--pre-sigma-mm` | `0.15` | Relief pre-filter sigma in mm |
| `--rbf-smoothing` | `400.0` | RBF smoothing coefficient |
| `--rbf-max-mm` | `3.0` | Local displacement limit in mm |
| `--lam2-sweep` | `()` | Additional coefficients for comparison |
| `--engine` | `CYCLES` | Scan preview renderer |
| `--samples` | `24` | Scan preview samples per panel |
| `--decimate-ratio` | `1.0` | Scan preview ratio in (0, 1] |
| `--denoise-cloth` | `False` | Smooth cloth normals outside the stitch guard band |
| `--deshadow` | `False` | Save the gain field and derive a corrected display albedo |
| `--glb-backend` | `blender` | Use python to export GLB without Blender |
| `--web-max-texture` | `0` | Maximum Python GLB texture edge in pixels, 0 for original size |

```python
from loomesh import PipelineConfig, plan, run

task = plan("./artifact", targets=["flattened_ply"], config=PipelineConfig(lam2=4.0))
report = run(task)
```

Input PLY must be binary little-endian with vertices first, floating XYZ and normals, optional
uchar RGB, and optional indexed faces. Unknown scalar vertex properties are preserved.
See the [engineering guide](docs/engineering.md) and [testing and validation guide](docs/testing.md).

## License

Released under the [MIT License](LICENSE).
