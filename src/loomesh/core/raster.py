"""Average projected samples and fill only enclosed gaps in the scan grid."""

import numpy as np
from scipy.ndimage import binary_closing

from loomesh.core.filters import masked_gaussian_filter

CHUNK_SIZE = 500_000


class ScanAccumulator:
    """Three local normal components followed by optional height, in millimetres."""

    def __init__(self, shape: tuple[int, int], *, height: bool = False) -> None:
        self.count = np.zeros(shape, dtype=np.int32)
        self.sums = np.zeros((4 if height else 3, *shape), dtype=np.float64)

    def add(self, col: np.ndarray, row: np.ndarray, *components: np.ndarray) -> None:
        index = np.rint(row).astype(np.intp) * self.count.shape[1] + np.rint(col).astype(np.intp)
        # Bound scratch storage even for a sparse scan spread over the entire grid.
        if not index.size:
            return
        start, stop = int(index.min()), int(index.max()) + 1
        if stop - start > 2 * len(index):
            np.add.at(self.count.ravel(), index, 1)
            for total, component in zip(self.sums, components, strict=True):
                np.add.at(total.ravel(), index, component)
            return
        index -= start
        self.count.ravel()[start:stop] += np.bincount(index)
        for total, component in zip(self.sums, components, strict=True):
            total.ravel()[start:stop] += np.bincount(index, weights=component)

    def resolve(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return averages, direct support, closed support and usable normal mask."""
        measured = self.count > 0
        closed = np.asarray(binary_closing(measured, structure=np.ones((5, 5), dtype=bool)), dtype=bool)
        closed |= measured
        holes = closed & ~measured
        inverse = np.zeros_like(self.count, dtype=np.float64)
        np.divide(1.0, self.count, out=inverse, where=measured)
        components = np.empty_like(self.sums, dtype=np.float32)
        np.multiply(self.sums, inverse, out=components)
        if holes.any():
            weights = measured.astype(np.float32)
            for plane in components:
                plane[holes] = masked_gaussian_filter(plane, weights, sigma=1.2)[holes]
        u, v, w = components[:3]
        length = np.sqrt(u**2 + v**2 + w**2)
        good = closed & (length > 1e-6)
        np.divide(components[:3], length, out=components[:3], where=good)
        return components, measured, closed, good
