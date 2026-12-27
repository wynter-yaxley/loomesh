"""Unicode-path PNG I/O with explicit OpenCV BGR and texture RGB conventions."""

from pathlib import Path

import cv2
import numpy as np


def read_bgr(path: Path) -> np.ndarray:
    data = np.frombuffer(path.read_bytes(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError("undecodable source texture")
    return image


def read_texture(path: Path) -> np.ndarray:
    return read_bgr(path)[:, :, ::-1]


def write_bgr(path: Path, bgr: np.ndarray, *, compression: int | None = None) -> None:
    params = [] if compression is None else [cv2.IMWRITE_PNG_COMPRESSION, compression]
    ok, buf = cv2.imencode(".png", bgr, params)
    if not ok:
        raise OSError("cannot encode PNG")
    path.write_bytes(buf.tobytes())


def write_texture(path: Path, rgb: np.ndarray) -> None:
    write_bgr(path, rgb[:, :, ::-1], compression=6)
