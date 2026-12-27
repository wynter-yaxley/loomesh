"""Persist a display mesh and its measured camera targets."""

from pathlib import Path

import numpy as np

from loomesh.core.assets.mesh import MESH_STEP, PixelBox, SurfaceMesh, preview_center
from loomesh.core.imaging.features import detail_boxes
from loomesh.workflows.aligned_scan import AlignedScan


def save_surface_mesh(
    mesh: SurfaceMesh, scan: AlignedScan, path: Path
) -> tuple[dict, tuple[PixelBox, PixelBox]]:
    """Record the two data-driven camera targets in meters."""
    np.savez(
        path,
        vertices=mesh.vertices_m,
        faces=mesh.faces,
        uvs=mesh.uvs,
        rotation_2d=mesh.rotation.astype(np.float64),
        rotation_deg=np.float64(mesh.angle_deg),
        center_offset_m=mesh.center_m.astype(np.float64),
    )
    low = mesh.vertices_m.min(axis=0)
    high = mesh.vertices_m.max(axis=0)
    main, detail = detail_boxes(np.where(scan.valid, scan.response, 0), 2)
    return {
        "mesh_step": MESH_STEP,
        "mesh_verts": len(mesh.vertices_m),
        "mesh_tris": len(mesh.faces),
        "mesh_bytes": path.stat().st_size,
        "bbox_min_m": low.tolist(),
        "bbox_max_m": high.tolist(),
        "bbox_size_m": (high - low).tolist(),
        "rotation_deg": float(mesh.angle_deg),
        "roi_motif_m": preview_center(mesh, scan.frame, scan.valid, main),
        "roi_detail_m": preview_center(mesh, scan.frame, scan.valid, detail),
    }, (main, detail)
