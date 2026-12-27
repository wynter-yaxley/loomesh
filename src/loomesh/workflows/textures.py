"""Unicode-path RGB texture I/O shared by surface products and display maps."""

from pathlib import Path

import cv2
import numpy as np


def read_texture(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("undecodable source texture")
    return image[:, :, ::-1]


def write_texture(path: Path, rgb: np.ndarray) -> None:
    ok, buf = cv2.imencode(".png", rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not ok:
        raise OSError("cannot encode display texture")
    path.write_bytes(buf.tobytes())
