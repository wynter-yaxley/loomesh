"""Public synthetic inputs. A tiled scan stream isolates point count from grid density."""

import struct

import cv2
import numpy as np

SPOTS = [
    (48, 52, 7),
    (175, 43, 9),
    (112, 66, 6),
    (62, 123, 10),
    (201, 125, 7),
    (148, 160, 8),
    (97, 151, 6),
    (188, 87, 6),
]


def scan(path, repeats=1):
    row, col = np.indices((200, 240))
    z = 0.08 * np.cos(2 * np.pi * col / 270)
    for a, b, r in SPOTS:
        z += 0.5 * np.exp(-((((col - a) ** 2 + (row - b) ** 2) / r**2) ** 2))
    dy, dx = np.gradient(z, 0.15)
    normal = np.stack((-dx, dy, np.ones_like(z)), axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    xyz = np.stack((col * 0.15, -row * 0.15, z), axis=2)
    vertices = np.concatenate((xyz, normal), axis=2).astype("<f4")
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {z.size * repeats}\n"
    header += "".join(f"property float {name}\n" for name in ("x", "y", "z", "nx", "ny", "nz"))
    header += "element face 1\nproperty list uchar int vertex_indices\nend_header\n"
    with path.open("xb") as stream:
        stream.write(header.encode())
        block = vertices.tobytes()
        for _ in range(repeats):
            stream.write(block)
        stream.write(b"\x03" + np.array([0, 240, 1], "<i4").tobytes())


def photo():
    rgb = np.full((1100, 1300, 3), 228, "u1")
    for a, b, r in SPOTS:
        cv2.circle(rgb, (50 + 5 * a, 50 + 5 * b), 5 * r, (31, 140, 190), -1, cv2.LINE_AA)
    return rgb


def _ifd(tags):
    entries = bytearray()
    tail = bytearray()
    start = 8 + 2 + 12 * len(tags) + 4
    formats = {1: "B", 3: "H", 4: "I", 7: "B", 11: "f"}
    for tag, (kind, values) in sorted(tags.items()):
        blob = (
            values
            if isinstance(values, bytes)
            else struct.pack("<" + formats[kind] * len(values), *values)
        )
        entries.extend(struct.pack("<HHI", tag, kind, len(values)))
        if len(blob) > 4:
            entries.extend(struct.pack("<I", start + len(tail)))
            tail.extend(blob)
        else:
            entries.extend(blob.ljust(4, b"\0"))
    return b"II" + struct.pack("<HIH", 42, 8, len(tags)) + entries + bytes(4) + tail


def camera(path):
    """Minimal little-endian RGGB TIFF with a unity DNG GainMap and a D50 forward matrix."""
    rgb = photo().astype("f4") / 255
    h, w = rgb.shape[0] * 2, rgb.shape[1] * 2
    linear = np.rint(((rgb + 0.055) / 1.055) ** 2.4 * 16384).astype("<u2")
    raw = np.empty((h, w), "<u2")
    for i, c in enumerate([0, 1, 1, 2]):
        raw[i // 2 :: 2, i % 2 :: 2] = linear[:, :, c]
    body = struct.pack(">10I4dI4f", 0, 0, h, w, 0, 1, 1, 1, 2, 2, 1, 1, 0, 0, 1, 1, 1, 1, 1)
    opcode = struct.pack(">5I", 1, 9, 1, 0, len(body)) + body
    matrix = [0.436075, 0.385065, 0.14308, 0.222504, 0.716879, 0.060617, 0.013932, 0.097105, 0.714173]
    tags = {
        256: (4, [w]),
        257: (4, [h]),
        258: (3, [16]),
        259: (3, [1]),
        262: (3, [32803]),
        273: (4, [0]),
        277: (3, [1]),
        278: (4, [h]),
        279: (4, [raw.nbytes]),
        33421: (3, [2, 2]),
        33422: (1, [0, 1, 1, 2]),
        50706: (1, [1, 4, 0, 0]),
        50714: (3, [0]),
        50717: (4, [16384]),
        50719: (3, [0, 0]),
        50720: (3, [w, h]),
        50728: (11, [1] * 3),
        50964: (11, matrix),
        51009: (7, opcode),
    }
    tags[273] = (4, [len(_ifd(tags))])
    with path.open("xb") as stream:
        stream.write(_ifd(tags))
        raw.tofile(stream)


def make_pair(folder, repeats=1):
    raw = folder / "raw"
    raw.mkdir(parents=True)
    camera(raw / "source.dng")
    scan(raw / "surface.ply", repeats)
