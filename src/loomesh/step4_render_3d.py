"""Step 4: Headless Blender 3D QA renderer for colored embroidery PLY.

Usage:
    blender.exe --background --python step4_render_3d.py -- \
        --ply <colored.ply> --frame <ply_frame.npz> --out <render_3d_check.png>
"""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loomesh.applications.render_scan import render_scan_preview


def main() -> None:
    render_scan_preview()


if __name__ == "__main__":
    main()
