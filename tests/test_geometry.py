"""Geometry hashes: equal for the same shape however it's written, different for a real edit."""

from __future__ import annotations

import pytest

shapely = pytest.importorskip("shapely")

from teehr_core.model.geometry import geometry_hash  # noqa: E402

SQUARE = shapely.Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])


def _one(geom) -> str:
    return geometry_hash([geom])[0].as_py()


def test_pinned_hash() -> None:
    # Fails if a shapely or GEOS upgrade changes snapping, normalizing or WKB: every
    # stored hash would then differ, so bump GEOMETRY_HASH_METHOD instead.
    assert _one(SQUARE) == "15815e7c26b51af51f409498a27fb6e8"


def test_same_shape_same_hash() -> None:
    reversed_ring = shapely.Polygon([(0, 0), (0, 1), (1, 1), (1, 0)])
    other_start = shapely.Polygon([(1, 1), (0, 1), (0, 0), (1, 0)])
    noise = shapely.Polygon([(0, 0), (1 + 1e-9, 0), (1, 1), (0, 1 - 1e-9)])
    with_z = shapely.Polygon([(0, 0, 5), (1, 0, 5), (1, 1, 5), (0, 1, 5)])
    assert {_one(g) for g in (SQUARE, reversed_ring, other_start, noise, with_z)} == {_one(SQUARE)}


def test_parts_in_any_order() -> None:
    a = shapely.box(0, 0, 1, 1)
    b = shapely.box(2, 2, 3, 3)
    assert _one(shapely.MultiPolygon([a, b])) == _one(shapely.MultiPolygon([b, a]))


def test_an_edit_changes_the_hash() -> None:
    moved = shapely.Polygon([(0, 0), (1.00001, 0), (1, 1), (0, 1)])  # about 1 m
    assert _one(moved) != _one(SQUARE)


def test_nulls_and_shape() -> None:
    hashes = geometry_hash([SQUARE, None])
    assert hashes[1].as_py() is None
    assert len(hashes[0].as_py()) == 32
