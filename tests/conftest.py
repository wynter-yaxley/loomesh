"""Expose checkout-only CI helpers without adding src to the import path."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# External dependencies and private data are only used on explicit suite selection.
collect_ignore = ["blender", "bench", "private"]
