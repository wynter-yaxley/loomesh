"""Expose checkout-only CI helpers without adding src to the import path."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# External dependencies and private data are only used on explicit suite selection.
collect_ignore = ["blender", "bench", "private"]


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Capture expanded identities before -k or marker deselection. Keep them local."""
    xml = config.getoption("xmlpath", default=None)
    if xml:
        output = Path(xml).with_suffix(".collected.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        collected = [
            [".".join(item.path.relative_to(config.rootpath).with_suffix("").parts), item.name]
            for item in items
        ]
        output.write_text(json.dumps(collected), encoding="utf8")
