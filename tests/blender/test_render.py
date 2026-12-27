"""Exercise the colored PLY preview through the actual Blender stage."""

from pathlib import Path

import cv2
import numpy as np

from loomesh import PipelineConfig, pipeline
from tests.blender.support import check_coverage, instrument
from tools.coverage_gate import BLENDER_PREVIEW, BLENDER_STEPS


def test_colored_ply_render(tmp_path):
    task = pipeline.plan(tmp_path, targets=["render"], config=PipelineConfig(samples=3))
    ap = task.paths
    ap.ensure_dirs()
    # A red-to-green gradient in X provides an independent orientation and color oracle.
    ap.colored_ply.write_text(
        """ply
format ascii 1.0
element vertex 4
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
element face 2
property list uchar int vertex_indices
end_header
-60 -45 0 255 0 0
60 -45 0 0 255 0
60 45 0 0 255 0
-60 45 0 255 0 0
3 0 1 2
3 0 2 3
""",
        encoding="ascii",
    )
    np.savez(
        ap.ply_frame,
        origin=np.zeros(3),
        basis=np.eye(3),
        u_min=-60,
        u_max=60,
        v_min=-45,
        v_max=45,
        mm_per_px=1,
    )
    stage = next(s for s in task.stages if s.name == "4")
    cmd = pipeline.command(task, stage, ap)
    cmd = instrument(
        cmd, ap.root, BLENDER_PREVIEW, BLENDER_STEPS[:1], Path(__file__).with_name("preview_probe.py")
    )
    pipeline.execute(stage, [*cmd, "--device", "CPU", "--res", "192x144"], ap)
    check_coverage(ap.root, BLENDER_PREVIEW, BLENDER_STEPS[:1])
    sheet = cv2.imread(str(ap.render_3d_check))
    assert sheet.shape == (288, 384, 3)
    for row in np.vsplit(sheet, 2):
        for panel in np.hsplit(row, 2):
            # Ignore the labels. A missing mesh or lost color attribute should fail.
            assert panel[56:88, 80:112, 1:].mean() > panel[56:88, 80:112, 0].mean() + 40
    assert sheet[58:84, 36:56].mean((0, 1)).argmax() == 2
    assert sheet[58:84, 136:156].mean((0, 1)).argmax() == 1
