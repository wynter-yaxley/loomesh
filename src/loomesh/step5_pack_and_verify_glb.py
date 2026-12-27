"""Step 5B: Build PBR mesh in Blender, export standard GLB + packed .blend,
then clear scene, re-import GLB, verify integrity, and render 4-panel Cycles QA check.

Usage:
    blender.exe --background --python step5_pack_and_verify_glb.py -- [--artifact-dir <dir>]
"""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loomesh.applications.blender import pack_assets


def main() -> None:
    pack_assets(flat=False)


if __name__ == "__main__":
    main()
