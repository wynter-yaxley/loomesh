"""Byte-level oracles deliberately use struct, not the product dtype."""

import struct

import numpy as np
import pytest

from loomesh.core.io_ply import atomic_output, inspect_ply, write_colors


def fixture(path, fields="red green blue", *, double=False, faces=True):
    kind, fmt = ("double", "d") if double else ("float", "f")
    names = fields.split()
    attrs = [f"property {kind} {k}" for k in ["x", "y", "z", "nx", "ny", "nz"]]
    header = [
        "ply",
        "format binary_little_endian 1.0",
        "comment kept",
        "element vertex 3",
        *attrs,
        *(f"property uchar {k}" for k in names),
    ]
    if faces:
        header += ["element face 2", "property list uchar int vertex_indices"]
    head = ("\r\n".join([*header, "end_header", ""])).encode()
    records = [
        struct.pack(
            "<" + fmt * 6 + "B" * len(names),
            x + 0.125,
            y,
            0.0,
            0.0,
            0.0,
            1.0,
            *range(11, 11 + len(names)),
        )
        for x, y in [(0, 0), (1, 0), (0, 1)]
    ]
    tail = (struct.pack("<BiiiBiiii", 3, 0, 1, 2, 4, 0, 1, 2, 0) if faces else b"") + b"vendor\x00"
    path.write_bytes(head + b"".join(records) + tail)
    return head, records, tail


def color(points):
    return np.tile(np.array([[9, 8, 7]], dtype=np.uint8), (len(points), 1))


def test_rgb_27_preserves_tail(tmp_path):
    src, dst = tmp_path / "in", tmp_path / "out"
    header, vs, tail = fixture(src)
    write_colors(src, dst, color, chunk_size=2)
    assert dst.read_bytes() == header + b"".join(v[:24] + bytes([9, 8, 7]) for v in vs) + tail
    assert src.read_bytes() == header + b"".join(vs) + tail


def test_no_rgb_24_adds_color(tmp_path):
    src, dst = tmp_path / "in", tmp_path / "out"
    header, vs, tail = fixture(src, "")
    write_colors(src, dst, color)
    new_header = header.replace(
        b"element face",
        b"property uchar red\r\nproperty uchar green\r\nproperty uchar blue\r\nelement face",
    )
    got = dst.read_bytes()
    assert got == new_header + b"".join(v + bytes([9, 8, 7]) for v in vs) + tail
    assert struct.unpack_from("<Biii", got, len(new_header) + 81) == (3, 0, 1, 2)


@pytest.mark.parametrize(
    "fields,double", [("red green blue alpha", False), ("blue intensity red alpha green", True)]
)
def test_rgba_28_and_extra_fields(tmp_path, fields, double):
    src, dst = tmp_path / "in", tmp_path / "out"
    h, vs, tail = fixture(src, fields, double=double)
    write_colors(src, dst, color)
    changed = bytearray()
    for v in vs:
        row = bytearray(v)
        for name, value in zip(("red", "green", "blue"), (9, 8, 7), strict=True):
            row[(48 if double else 24) + fields.split().index(name)] = value
        changed.extend(row)
    assert dst.read_bytes() == h + changed + tail


def test_reject_bad_layout(tmp_path):
    src, dst = tmp_path / "in", tmp_path / "out"
    h, vs, tail = fixture(src)
    dst.write_bytes(b"previous")
    data = src.read_bytes()
    for broken in (
        b"ply\nformat binary_little_endian 1.0\nelement vertex 1\nend_header\n",
        h + vs[0],
        data[:-12],
        data.replace(b"float nx", b"float x"),
        data.replace(b"float nx", b"float tx"),
        data.replace(b"little", b"big"),
        data.replace(b"uchar red", b"uchar alpha"),
        data.replace(b"vertex 3", b"vertex 30"),
        data.replace(tail, struct.pack("<Bi", 3, 3) + tail[5:]),
    ):
        src.write_bytes(broken)
        with pytest.raises(ValueError):
            write_colors(src, dst, color)
        assert dst.read_bytes() == b"previous"
        assert src.read_bytes() == broken


@pytest.mark.parametrize("faces", [True, False])
def test_chunk_boundaries(tmp_path, faces):
    src = tmp_path / "in"
    fixture(src, "", faces=faces)
    results = []
    for chunk in (1, 2, 3, 7):
        out = tmp_path / f"out-{chunk}"
        write_colors(src, out, color, chunk_size=chunk)
        assert inspect_ply(out).n_faces == (2 if faces else 0)
        results.append(out.read_bytes())
    assert len(set(results)) == 1


def test_failure_is_not_published(tmp_path):
    src, dst = tmp_path / "in", tmp_path / "out"
    fixture(src)
    dst.write_bytes(b"previous")

    def fail(points):
        if points["x"][0] > 1:
            raise RuntimeError("interrupted write")
        return color(points)

    with pytest.raises(RuntimeError, match="interrupted"):
        write_colors(src, dst, fail, chunk_size=1)
    assert dst.read_bytes() == b"previous"
    assert not list(tmp_path.glob("*.part"))
    write_colors(src, dst, color)


def test_path_alias_rejected(tmp_path):
    src = tmp_path / "in"
    fixture(src)
    alias = tmp_path / "alias"
    alias.hardlink_to(src)
    for name in (alias, src):
        with pytest.raises(ValueError):
            write_colors(src, name, color)
    with atomic_output(src, tmp_path / "out"), pytest.raises(RuntimeError):
        write_colors(src, tmp_path / "out", color)


def test_header_requires_signature_and_end(tmp_path):
    path = tmp_path / "invalid.ply"
    for data, reason in [(b"bad\n", "signature"), (b"ply\n", "unterminated")]:
        path.write_bytes(data)
        with pytest.raises(ValueError, match=reason):
            inspect_ply(path)


def test_invalid_face_sizes_and_color_count(tmp_path):
    src, out = tmp_path / "scan.ply", tmp_path / "out.ply"
    head, vertices, faces = fixture(src)
    for size, reason in [(2, "face size"), (255, "truncated face")]:
        src.write_bytes(head + b"".join(vertices) + bytes([size]) + faces[1:])
        with pytest.raises(ValueError, match=reason):
            inspect_ply(src)
    fixture(src)
    with pytest.raises(ValueError, match="triplet"):
        write_colors(src, out, lambda block: color(block)[:-1])
    assert not out.exists()
