"""Strict little-endian PLY streams. Keep unknown scalar properties and vendor tails."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

# The CLI checks locks and file identities even on a complete cache hit.
if TYPE_CHECKING:
    import numpy as np

_TYPES = dict(
    zip(
        ["char", "uchar", "short", "ushort", "int", "uint", "float", "double"],
        ["i1", "u1", "i2", "u2", "i4", "u4", "f4", "f8"],
        strict=True,
    )
)
_TYPES.update(
    dict(
        zip(
            ["int8", "uint8", "int16", "uint16", "int32", "uint32", "float32", "float64"],
            list(_TYPES.values()),
            strict=True,
        )
    )
)
RGB = ("red", "green", "blue")


@dataclass(frozen=True)
class Layout:
    header: bytes
    n_verts: int
    dtype: np.dtype
    n_faces: int
    colors: tuple[str, ...]
    insert_at: int

    @property
    def tail(self) -> int:
        return len(self.header) + self.n_verts * self.dtype.itemsize

    def colored(self) -> Layout:
        import numpy as np

        if self.colors:
            return self
        nl = b"\r\n" if b"\r\n" in self.header else b"\n"
        extra = b"".join(b"property uchar " + k.encode() + nl for k in RGB)
        header = self.header[: self.insert_at] + extra + self.header[self.insert_at :]
        dtype = np.dtype(self.dtype.descr + [(name, "u1") for name in RGB])
        return Layout(header, self.n_verts, dtype, self.n_faces, RGB, self.insert_at + len(extra))


def _validate_faces(path, offset, count, idx, vertex_limit):
    """Vectorize common runs of triangles; handle mixed polygons without reading the tail into RAM."""
    import numpy as np

    if not count:
        return
    size = Path(path).stat().st_size
    if size - offset < count * (1 + 3 * idx.itemsize):
        raise ValueError("truncated face data")
    with open(path, "rb") as f:
        f.seek(offset)
        remaining = count
        while remaining:
            start = f.tell()
            lead = f.read(1)
            if not lead or lead[0] < 3:
                raise ValueError("invalid face size")
            width = lead[0]
            record = np.dtype([("n", "u1"), ("indices", idx, width)])
            # Mixed polygon runs can be short; cap speculative reads.
            batch = min(remaining, 65536 if width == 3 else 512, (size - start) // record.itemsize)
            if not batch:
                raise ValueError("truncated face")
            f.seek(start)
            faces = np.fromfile(f, dtype=record, count=batch)
            if len(faces) != batch:
                raise ValueError("truncated face")
            changed = np.flatnonzero(faces["n"] != width)
            used = int(changed[0]) if changed.size else batch
            if not used:
                raise ValueError("face changed while reading")
            ids = faces["indices"][:used]
            if ids.min() < 0 or ids.max() >= vertex_limit:
                raise ValueError("face index outside vertex range")
            f.seek(start + used * record.itemsize)
            remaining -= used


def _vertex_schema(props: list[tuple[str, str]]) -> tuple[np.dtype, tuple[str, ...]]:
    import numpy as np

    dtype = np.dtype(props)
    names = dtype.names
    if not names:
        raise ValueError("empty vertex layout")
    required = ("x", "y", "z", "nx", "ny", "nz")
    if any(k not in names or dtype[k].kind != "f" for k in required):
        raise ValueError("floating XYZ and normals required")
    colors = ()
    for keys in (RGB, ("r", "g", "b")):
        present = set(keys).intersection(names)
        if present:
            if colors or len(present) != 3 or any(dtype[k] != np.dtype("u1") for k in keys):
                raise ValueError("expected exactly one complete uchar RGB triplet")
            colors = keys
    return dtype, colors


def _declarations(path, header):
    with open(path, "rb") as src:
        while True:
            line = src.readline(65537)
            if not line or len(line) > 65536 or len(header) > 2**20:
                raise ValueError("invalid or unterminated PLY header")
            before = len(header)
            header.extend(line)
            words = line.decode("ascii").split()
            if not before:
                if words != ["ply"]:
                    raise ValueError("missing PLY signature")
                continue
            if not words or words[0] in ("comment", "obj_info"):
                continue
            yield before, line, words


def inspect_ply(path: Path | str) -> Layout:
    """Require vertex first, optional indexed faces, and finite-size scalar vertex fields."""
    import numpy as np

    props = []
    nv = nf = 0
    section = ""
    index = None
    insert_at = 0
    header = bytearray()
    for before, line, words in _declarations(path, header):
        match words:
            case ["format", "binary_little_endian", "1.0"] if not section:
                section = "format"
            case ["element", "vertex", count] if section == "format":
                nv = int(count)
                section = "vertex"
            case ["element", "face", count] if section == "vertex":
                nf = int(count)
                insert_at = before
                section = "face"
            case ["property", kind, name] if section == "vertex" and kind in _TYPES:
                props.append((name, "<" + _TYPES[kind]))
            case ["property", "list", size, kind, "vertex_indices" | "vertex_index"] if (
                section == "face"
                and index is None
                and _TYPES.get(size) == "u1"
                and _TYPES.get(kind) in ("i4", "u4", "u2", "i2", "u1")
            ):
                index = np.dtype("<" + _TYPES[kind])
            case ["end_header"]:
                insert_at = insert_at or before
                break
            case _:
                raise ValueError(f"unsupported PLY declaration: {line[:96]!r}")
    if nv <= 0 or nf < 0 or (nf and index is None):
        raise ValueError("invalid PLY counts or missing face layout")
    dtype, colors = _vertex_schema(props)
    layout = Layout(bytes(header), nv, dtype, nf, colors, insert_at)
    if layout.tail > Path(path).stat().st_size:
        raise ValueError("truncated vertex data")
    _validate_faces(path, layout.tail, nf, index, nv)
    return layout


def vertex_layout(path: Path | str) -> tuple[int, np.dtype, int]:
    layout = inspect_ply(path)
    return layout.n_verts, layout.dtype, len(layout.header)


@contextmanager
def exclusive(path: Path | str) -> Iterator[None]:
    """OS releases advisory locks even if a writer crashes. Never unlink a live lock."""
    with Path(path).open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"another writer owns {path}") from exc
        yield


def check_distinct(source: Path | str, target: Path | str) -> None:
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve() or (target.exists() and target.samefile(source)):
        raise ValueError("output aliases input")


@contextmanager
def atomic_output(source: Path | str, target: Path | str) -> Iterator[Path]:
    target = Path(target)
    check_distinct(source, target)
    with exclusive(target.with_name("." + target.name + ".lock")):
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as tmp:
            staged = Path(tmp.name)
        try:
            yield staged
            staged.replace(target)
        finally:
            staged.unlink(missing_ok=True)


def write_colors(
    source: Path | str,
    target: Path | str,
    sample: Callable[[np.ndarray], np.ndarray],
    *,
    chunk_size: int = 500_000,
) -> int:
    """Call sample on one structured vertex block at a time and replace just the RGB bytes."""
    import numpy as np

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    src = inspect_ply(source)
    dst = src.colored()
    original = Path(source).stat().st_size
    with atomic_output(source, target) as staged:
        with open(source, "rb") as reader, staged.open("wb") as writer:
            reader.seek(len(src.header))
            writer.write(dst.header)
            for start in range(0, src.n_verts, chunk_size):
                n = min(chunk_size, src.n_verts - start)
                points = np.fromfile(reader, dtype=src.dtype, count=n)
                if len(points) != n:
                    raise ValueError("incomplete vertex block")
                points.flags.writeable = False
                colors = sample(points)
                if colors.shape != (n, 3) or colors.dtype != np.uint8:
                    raise ValueError("expected one uint8 RGB triplet per vertex")
                result = np.empty(n, dtype=dst.dtype)
                result.view("u1").reshape(n, -1)[:, : src.dtype.itemsize] = points.view("u1").reshape(
                    n, -1
                )
                for name, channel in zip(dst.colors, colors.T, strict=True):
                    result[name] = channel
                result.tofile(writer)
            shutil.copyfileobj(reader, writer, length=2**20)
        if staged.stat().st_size != original + dst.tail - src.tail:
            raise ValueError("unexpected output size")
    return src.n_verts
