"""Automatic correspondence search under a known non-projective deformation."""

import json

import cv2
import numpy as np

from loomesh import ArtifactPaths, PipelineConfig
from loomesh.workflows.global_alignment import estimate_global_alignment
from loomesh.workflows.local_alignment import refine_and_colorize


def test_automatic_local_color_registration(tmp_path):
    ap = ArtifactPaths(tmp_path)
    ap.ensure_dirs()
    ap.raw.mkdir(exist_ok=True)
    rows, cols = 610, 720
    y, x = np.indices((rows, cols), dtype="f4")
    relief = np.zeros_like(x)
    rng = np.random.default_rng(137)
    for a, b, r in rng.integers([36, 36, 6], [cols - 36, rows - 36, 22], (150, 3)):
        cv2.circle(relief, (int(a), int(b)), int(r), 1, -1)
    z = cv2.GaussianBlur(relief, (0, 0), 2)
    normals = np.hypot(*np.gradient(z))

    # Shear varies with the row. The inverse is analytic, no predicted correspondences.
    def shift(row):
        return 4 * np.cos(2 * np.pi * (row - 300) / 500)

    photo = cv2.remap(relief, x - shift(y), y, cv2.INTER_LINEAR)
    np.save(ap.dng_feat, photo)
    rgb = np.stack([x / 3, y / 3, np.full_like(x, 147)], axis=2).astype("u1")
    assert cv2.imwrite(str(ap.dng_srgb), rgb[..., ::-1])
    np.savez(ap.ply_maps, normal_hf=normals, height_hp=z, inner_mask=np.ones_like(x, bool))
    np.savez(ap.ply_frame, origin=np.zeros(3), basis=np.eye(3), u_min=0, v_max=0, mm_per_px=0.15)
    # Test vertices deliberately miss every fitting window center.
    u, v = np.mgrid[125:600:19, 125:483:19].reshape(2, -1)
    vertices = np.zeros((len(u), 6), "<f4")
    vertices[:, 0], vertices[:, 1], vertices[:, 5] = u * 0.15, -v * 0.15, 1
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(u)}\n"
    header += "".join(f"property float {name}\n" for name in ("x", "y", "z", "nx", "ny", "nz"))
    ap.raw_ply.write_bytes(
        (header + "element face 0\nproperty list uchar int vertex_indices\nend_header\n").encode()
        + vertices.tobytes()
    )
    estimate_global_alignment(ap, coarse_only=True)
    refine_and_colorize(ap, PipelineConfig(), from_coarse=True)
    with np.load(ap.alignment_result) as result:
        report = json.loads(str(result["metrics_json"]))
        assert report["mode"] == "homog_plus_rbf" and report["n_validation"] > 0
        H = result["H_ply_to_dng"]
        truth = np.stack([u + shift(v), v])

        def error(col, row):
            xy = H @ np.stack([col, row, np.ones_like(u)])
            return np.percentile(np.linalg.norm(xy[:2] / xy[2] - truth, axis=0), 95)

        before = error(u, v)
        after = error(u + result["flow_dx"][v, u], v + result["flow_dy"][v, u])
        print("independent P95 (scan px)", before, after)
        assert after < 1.0 and after < before / 2
        assert result["vertex_valid"].all()
        a, b = x.astype(float) + result["flow_dx"], y.astype(float) + result["flow_dy"]
        tx, ty, tw = H @ np.stack([a.ravel(), b.ravel(), np.ones(x.size)])
        tre = np.hypot((tx / tw).reshape(x.shape) - (x + shift(y)), (ty / tw).reshape(y.shape) - y)
        valid = (x + shift(y) >= 0) & (x + shift(y) < cols - 1)
        motif = (relief > 0.1) & valid
        edge = motif & ((x < 110) | (x >= cols - 110) | (y < 110) | (y >= rows - 110))
        for label, region, limit in (("all", valid, 2.65), ("motif", motif, 1.82), ("edge", edge, 2.12)):
            stats = np.percentile(tre[region], [50, 95, 99, 100])
            print(label, "TRE px p50/p95/p99/max", stats, "image fraction", region.mean())
            assert stats[1] < limit
    data = ap.colored_ply.read_bytes().split(b"end_header\n", 1)[1]
    colors = np.frombuffer(data, dtype=[("position_normal", "<f4", 6), ("rgb", "u1", 3)])["rgb"]
    np.testing.assert_allclose(colors[:, :2], truth.T / 3, atol=1.6)


def test_periodic_patches_preserve_trusted_identity():
    from loomesh.core.registration.local import refine_local_alignment
    from loomesh.core.registration.matching import ScanFeatures, extract_photo_features, normalize_scan

    mask = np.ones((610, 720), bool)
    for period in range(12, 21):
        tile = np.random.default_rng(42).random((610, period), dtype="f4")
        tile = cv2.GaussianBlur(tile, (0, 0), 2)
        image = np.tile((tile - tile.min()) / np.ptp(tile), (1, 720 // period + 1))[:, :720].copy()
        for a, b, r in ((40, 42, 30), (664, 540, 31), (633, 53, 26), (51, 567, 20)):
            cv2.circle(image, (a, b), r, 1, -1)
        normals = np.hypot(*np.gradient(cv2.GaussianBlur(image, (0, 0), 2)))
        scan = ScanFeatures(normalize_scan(normals, mask), mask, image, normals)
        result = refine_local_alignment(scan, extract_photo_features(image, 2), np.eye(3), 0.8, 400, 20)
        assert result.metrics["mode"] == "homog" and not result.dx.any() and not result.dy.any(), period
