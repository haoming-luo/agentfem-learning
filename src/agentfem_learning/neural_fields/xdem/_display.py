"""Crack-aware visualization topology, independent of training and integration."""

from dataclasses import dataclass

import numpy as np

from .cut_domain import UnsupportedCutCellError, _clip_half_plane, _segment_intersects_cell


@dataclass(frozen=True)
class DisplayMesh:
    coordinates: np.ndarray
    sample_points: np.ndarray
    side: np.ndarray
    crack: np.ndarray
    cells: tuple[tuple[int, ...], ...]


def _pieces(quad, crack, tol):
    # Split the containing cell, not the material, along the line extension.
    # Reuse the same node IDs there and at active tips. Add the tip itself and
    # an interior face station even when a whole slit fits in a single cell.
    start = np.asarray(crack.start)
    normal = np.asarray(crack.normal)
    tangent = np.asarray(crack.tangent)
    for sign in (1, -1):
        piece = _clip_half_plane(quad, start, normal, sign, 0.0)
        if len(piece) < 3:
            continue
        points = []
        for a, b in zip(piece, np.roll(piece, -1, axis=0), strict=True):
            if np.linalg.norm(b - a) <= tol:
                continue
            points.append(a)
            if max(abs((a - start) @ normal), abs((b - start) @ normal)) > tol:
                continue
            sa, sb = (a - start) @ tangent, (b - start) @ tangent
            knots = [0.0, crack.length / 2, crack.length]
            for s in knots if sa < sb else reversed(knots):
                if min(sa, sb) + tol < s < max(sa, sb) - tol:
                    points.append(start + s * tangent)
        if len(points) >= 3:
            yield sign, np.array(points)


def split_grid(coordinates, problem):
    """Create a full-area inspection mesh. The original sample grid is not modified."""
    source = np.asarray(coordinates)
    xy = source.astype(float)
    n = round(np.sqrt(len(xy)))
    if n * n != len(xy) or n < 2 or xy.shape != (n * n, 2) or not np.isfinite(xy).all():
        raise ValueError("Expected the provider's finite square sampling grid.")
    grid = xy.reshape(n, n, 2)
    x, y = grid[0, :, 0], grid[:, 0, 1]
    if not (
        np.all(np.diff(x) > 0)
        and np.all(np.diff(y) > 0)
        and np.all(grid[:, :, 0] == x)
        and np.all(grid[:, :, 1] == y[:, None])
    ):
        raise ValueError("Expected a row-major rectilinear grid.")
    scale = max(np.max(np.abs(xy)), *np.ptp(xy, axis=0))
    tol = scale * 64 * np.finfo(float).eps
    active = set(problem.active_tip_ids)
    labels = {}
    for k, crack in enumerate(problem.cracks.cracks, 1):
        lo = np.minimum(crack.start, crack.end) - tol
        hi = np.maximum(crack.start, crack.end) + tol
        js = np.flatnonzero((y[1:] >= lo[1]) & (y[:-1] <= hi[1]))
        ii = np.flatnonzero((x[1:] >= lo[0]) & (x[:-1] <= hi[0]))
        for j in js:
            for i in ii:
                box = (x[i], x[i + 1], y[j], y[j + 1])
                corners = grid[j : j + 2, i : i + 2].reshape(-1, 2) - crack.start
                on_line = np.abs(corners @ crack.normal) <= tol
                along = corners @ crack.tangent
                touches = np.any(on_line & (along >= -tol) & (along <= crack.length + tol))
                if touches or _segment_intersects_cell(crack, box, tol):
                    if (j, i) in labels:
                        raise UnsupportedCutCellError(
                            "Refine the display grid to separate cracks."
                        )
                    labels[j, i] = k, crack

    points, samples, sides, ids, cells = [], [], [], [], []
    lookup = {}

    def vertex(pt, label=0, sign=0, sample=None):
        key = (*np.rint(pt / tol).astype(np.int64), label, sign)
        if key not in lookup:
            lookup[key] = len(points)
            points.append(pt)
            samples.append(pt if sample is None else sample)
            sides.append(sign)
            ids.append(label)
        return lookup[key]

    def face(pt, label, crack, sign):
        offset = pt - crack.start
        t = offset @ crack.tangent
        if abs(offset @ crack.normal) > tol or not -tol <= t <= crack.length + tol:
            return vertex(pt)
        eps = max(1.0e-7 * crack.length, scale * 4 * np.finfo(source.dtype).eps)
        for tip in crack.tips:
            if np.linalg.norm(pt - tip.point) <= tol and tip.tip_id in active:
                # Singular stress has no nodal value. Take one common sample
                # just ahead; never use this display value for SIF extraction.
                return vertex(pt, sample=pt + eps * np.asarray(tip.extension_direction))
        base = pt
        # At an inactive boundary endpoint, step toward the interior first.
        if t <= tol or t >= crack.length - tol:
            base = base + (eps if t <= tol else -eps) * np.asarray(crack.tangent)
        sample = np.clip(
            base + sign * eps * np.asarray(crack.normal), (x[0], y[0]), (x[-1], y[-1])
        )
        if sign * ((sample - crack.start) @ crack.normal) <= 0:
            raise ValueError("The display sample cannot resolve the requested crack face.")
        return vertex(pt, label, sign, sample)

    # A tip inside a cell may introduce a point on a neighbouring edge
    # outside the slit. Insert that point in *both* rims: after warp a
    # hanging node on a nonlinear field would produce a spurious opening.
    pieces = {}
    splits = {}
    for (j, i), (label, crack) in labels.items():
        quad = grid[[j, j, j + 1, j + 1], [i, i + 1, i + 1, i]]
        pieces[j, i] = list(_pieces(quad, crack, tol))
        for _, polygon in pieces[j, i]:
            for pt in polygon:
                for axis, a, b in ((0, x, y), (1, y, x)):
                    col, row = (i, j) if axis == 0 else (j, i)
                    if not a[col] + tol < pt[axis] < a[col + 1] - tol:
                        continue
                    for index in (row, row + 1):
                        if abs(pt[1 - axis] - b[index]) <= tol:
                            key = (axis, col, index)
                            values = splits.setdefault(key, [])
                            if not any(np.linalg.norm(pt - v) <= tol for v in values):
                                values.append(pt)

    def conform(poly, j, i):
        for a, b in zip(poly, np.roll(poly, -1, axis=0), strict=True):
            yield a
            for axis, start, end in ((0, j, i), (1, i, j)):
                if abs(a[1 - axis] - b[1 - axis]) > tol:
                    continue
                for index in (start, start + 1):
                    for pt in sorted(
                        splits.get((axis, end, index), ()),
                        key=lambda p: p[axis],
                        reverse=bool(a[axis] > b[axis]),
                    ):
                        if (
                            abs(pt[1 - axis] - a[1 - axis]) <= tol
                            and min(a[axis], b[axis]) + tol
                            < pt[axis]
                            < max(a[axis], b[axis]) - tol
                        ):
                            yield pt

    neighbours = set()
    for axis, col, row in splits:
        for k in (row - 1, row):
            neighbours.add((k, col) if axis == 0 else (col, k))
    for j in range(n - 1):
        for i in range(n - 1):
            lower = j * n + i
            quad = xy[[lower, lower + 1, lower + n + 1, lower + n]]
            if (j, i) not in labels and (j, i) not in neighbours:
                cells.append(tuple(map(vertex, quad)))
                continue
            for sign, poly in pieces.get((j, i), [(0, quad)]):
                center = poly.mean(axis=0)
                poly = list(conform(poly, j, i))
                rim = [face(pt, *labels[j, i], sign) if sign else vertex(pt) for pt in poly]
                for pos, a in enumerate(poly):
                    b = poly[(pos + 1) % len(poly)]
                    da, db = a - center, b - center
                    if da[0] * db[1] - da[1] * db[0] > tol**2:
                        cells.append((vertex(center), rim[pos], rim[(pos + 1) % len(poly)]))
    return DisplayMesh(
        np.array(points), np.array(samples), np.array(sides), np.array(ids), tuple(cells)
    )
