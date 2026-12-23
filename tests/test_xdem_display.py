"""Split physical surfaces, not just the two trace polylines."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
from agentfem import fracture

from agentfem_learning.neural_fields.xdem._display import split_grid


def display(crack, n=9):
    axis = np.linspace(-1, 1, n)
    grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    problem = SimpleNamespace(
        cracks=fracture.crack_set(crack),
        active_tip_ids=tuple(t.tip_id for t in crack.tips if abs(t.point[0]) < 1),
    )
    return split_grid(grid, problem)


@pytest.mark.parametrize(
    "start,end",
    [
        ((-0.5, 0), (0.5, 0)),
        ((-0.70, 0.07), (0.88, 0.07)),
        ((0.6, 0.6), (-0.6, -0.6)),
        ((-0.62, 0.17), (0.77, -0.18)),
        ((0.13, 0.12), (0.2, 0.21)),
        ((-1.0, 0.0), (0.12, 0.0)),
        ((-0.75, 0.5), (0.48, -0.32)),
        ((-0.5, -0.49), (-0.5, 0.38)),
    ],
)
def test_no_hanging_edges_or_smeared_crack(start, end):
    crack = fracture.segment("slit", start=start, end=end)
    mesh = display(crack)
    edges = Counter()
    area = 0.0
    for cell in mesh.cells:
        polygon = mesh.coordinates[list(cell)]
        assert len(cell) == len(set(cell))
        assert not {-1, 1}.issubset(mesh.side[list(cell)])
        following = np.roll(polygon, -1, axis=0)
        signed = (polygon[:, 0] @ following[:, 1] - polygon[:, 1] @ following[:, 0]) / 2
        assert signed > 0
        area += signed
        edges.update(
            tuple(sorted((a, b))) for a, b in zip(cell, cell[1:] + cell[:1], strict=True)
        )
    assert area == pytest.approx(4)
    length = 0.0
    for (a, b), count in edges.items():
        if count == 2:
            continue
        assert count == 1
        pts = mesh.coordinates[[a, b]]
        if any(np.allclose(pts[:, axis], edge) for axis in (0, 1) for edge in (-1, 1)):
            continue
        np.testing.assert_allclose((pts - start) @ crack.normal, 0, atol=1e-12)
        s = (pts - start) @ crack.tangent
        assert s.min() >= -1e-12 and s.max() <= crack.length + 1e-12
        length += np.linalg.norm(pts[1] - pts[0])
    assert length == pytest.approx(2 * crack.length)
    for sign in [-1, 1]:
        select = mesh.side == sign
        assert select.any()
        offset = (mesh.sample_points[select] - mesh.coordinates[select]) @ crack.normal
        assert np.all(sign * offset > 0)
        assert np.all(np.abs(mesh.sample_points[select]) <= 1)
