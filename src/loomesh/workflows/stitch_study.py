"""Opt-in analysis products. Keep light observations and virtual paths out of geometry fitting."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from loomesh.core.files import digest
from loomesh.core.stitches.lighting import light_axes
from loomesh.core.stitches.model import Stitches
from loomesh.core.stitches.routing import Window, preview_route
from loomesh.workflows.textures import read_bgr


@dataclass(frozen=True)
class StudyOptions:
    """Optional inputs for the experimental method, independent of acquisition settings."""

    light_frames: tuple[Path, ...] | None = None
    preview_window: Window | None = None


def _lighting(folder, paths):
    if len(paths) != 4:
        raise ValueError("Supply four registered sRGB frames in right, top, left, bottom order")
    planes = []
    hashes = []
    for path in paths:
        rgb = read_bgr(path)[:, :, ::-1].astype("f4") / 255
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        planes.append(linear @ np.array([0.2126, 0.7152, 0.0722], "f4"))
        hashes.append(digest(path))
    axis, strength = light_axes(np.stack(planes))
    np.savez_compressed(folder / "light_axes.npz", axis2=axis, strength=strength)
    return {"sha256": hashes, "order": ["right", "top", "left", "bottom"], "shape": list(strength.shape)}


def study_outputs(
    folder: Path,
    options: StudyOptions,
    stitches: Stitches,
    ids: np.ndarray,
    contacts: dict,
    bundles: dict,
) -> dict:
    """Publish evidence alongside the model within the caller's temporary directory."""
    np.savez_compressed(folder / "bundles.npz", **bundles)
    result: dict = {
        "visible_spans": len(bundles["xy_mm"]),
        "bounded_spans": int(bundles["observed"].all(1).sum()),
        "arrangement_counts": np.bincount(bundles["arrangement"], minlength=4).tolist(),
    }
    if options.light_frames is not None:
        result["lighting"] = _lighting(folder, options.light_frames)
    if options.preview_window is not None:
        plan = preview_route(stitches, ids, contacts, options.preview_window)
        (folder / "preview_path.json").write_text(
            json.dumps(plan, allow_nan=False) + "\n", encoding="utf8"
        )
        result["preview"] = {
            "window_mm": plan["window_mm"],
            "segments": len(plan["segments"]),
            "simulation_only": True,
        }
    return result
