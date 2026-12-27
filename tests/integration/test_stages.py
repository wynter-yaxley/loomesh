"""Exercise installed stage modules against a deterministic binary scan."""

import subprocess
import sys

import numpy as np

from loomesh import ArtifactPaths, plan
from loomesh.workflows.runner import command


def test_project_bake_and_flatten(tmp_path):
    # This test supplies aligned feature maps. Registration accuracy belongs to M3.
    import cv2

    raw = tmp_path / "outside scan.ply"
    ap = ArtifactPaths(tmp_path / "case", raw)
    ap.ensure_dirs()
    # The grid starts at (u_min, v_max). Local v decreases with image row.
    y, x = np.mgrid[36:-37:-1, -48:49]
    height = 0.03 * x - 0.02 * y
    # Unit conversion and slopes chosen so that a nontrivial known plane is fitted.
    coords = np.stack((x * 0.15, y * 0.15, height), axis=-1)
    normals = np.broadcast_to([-0.2, 0.02 / 0.15, 1.0], coords.shape)
    points = np.concatenate((coords, normals), axis=-1).reshape(-1, 6).astype("<f8")
    head = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n"
    head += "".join(f"property double {k}\n" for k in ("x", "y", "z", "nx", "ny", "nz"))
    head += "end_header\n"
    raw.write_bytes(head.encode() + points.tobytes())
    task = plan(ap.root, ply=raw, targets=["flatten", "assets"])

    def invoke(name, *extra):
        stage = next(s for s in task.stages if s.name == name)
        args = command(task, stage, ap)
        return subprocess.run(
            args + list(extra), check=True, timeout=100, capture_output=True, text=True
        ).stdout

    invoke("2")
    with np.load(ap.ply_maps) as maps:
        shape = maps["height_map"].shape
    rows, cols = np.indices(shape)
    feature = ((rows - shape[0] / 2) ** 2 + (cols - shape[1] / 2) ** 2 < 50).astype("f4")
    np.save(ap.dng_feat, feature)
    assert cv2.imwrite(str(ap.dng_srgb), np.full((*shape, 3), 180, dtype="u1"))
    zeros = np.zeros(shape, dtype="f4")
    np.savez(
        ap.alignment_result, H_ply_to_dng=np.eye(3), chosen_mode="homog", flow_dx=zeros, flow_dy=zeros
    )
    invoke("5a", "--textures-only")
    assert ap.albedo_png.is_file() and ap.roughness_png.is_file()
    assert not ap.mesh_data.exists()
    # A known affine height field, with known zero residual after flattening.
    np.savez(
        ap.ply_frame,
        origin=np.zeros(3),
        basis=np.eye(3),
        u_min=-48 * 0.15,
        v_max=36 * 0.15,
        mm_per_px=0.15,
        grid_h=73,
        grid_w=97,
    )
    valid = np.ones(height.shape, dtype=bool)
    np.savez(
        ap.ply_maps,
        height_map=height,
        normal_hf=np.zeros_like(height),
        inner_mask=valid,
        valid_mask=valid,
        measured_mask=valid,
    )
    np.save(ap.dng_feat, (x * x + y * y < 50).astype("f4"))
    np.savez(
        ap.alignment_result,
        H_ply_to_dng=np.eye(3),
        chosen_mode="homog",
        flow_dx=np.zeros_like(height),
        flow_dy=np.zeros_like(height),
    )
    from loomesh.core.io_ply import inspect_ply, write_colors

    write_colors(raw, ap.colored_ply, lambda p: np.zeros((len(p), 3), dtype="u1"))
    output = invoke("6a", "--lam2", "4", "--ply-only")
    assert "chosen lam2=4.0" in output and output.count("cloth std=") == 1
    layout = inspect_ply(ap.flattened_colored_ply)
    assert layout.dtype["x"] == np.dtype("<f8")
    result = np.fromfile(ap.flattened_colored_ply, dtype=layout.dtype, offset=len(layout.header))
    np.testing.assert_array_equal(result["x"], points[:, 0])
    np.testing.assert_array_equal(result["y"], points[:, 1])
    assert np.isfinite(result["z"]).all()
    assert np.std(result["z"]) < np.std(points[:, 2]) * 0.1
    assert ap.flatten_surface.exists() and not ap.mesh_data_flat.exists()


def test_display_stage_selects_only_requested_maps(tmp_path):
    from tools.asset_fixture import make_assets

    ap = make_assets(tmp_path)
    valid = np.ones((128, 128), bool)
    np.savez(ap.ply_frame, mm_per_px=0.15)
    np.savez(ap.texture_validity, feature=valid, embroidery=~valid, albedo=valid)
    cmd = [
        sys.executable,
        "-m",
        "loomesh.applications.stages.prepare_display_textures",
        "--artifact-dir",
        str(tmp_path),
    ]
    for flags in ([], ["--denoise-cloth"]):
        assert subprocess.run([*cmd, *flags], capture_output=True).returncode == 2
    subprocess.run([*cmd, "--denoise-cloth", "--flat"], check=True)
    assert ap.display_normal_flat_png.exists() and not ap.display_albedo_png.exists()
    subprocess.run([*cmd, "--deshadow"], check=True)
    assert ap.display_albedo_png.exists() and not ap.display_normal_png.exists()
