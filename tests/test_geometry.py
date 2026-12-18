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


def test_prepare_layer_adds_bounds_and_hashes() -> None:
    import pyarrow as pa

    from teehr_core.model.dataset_types import layer_columns
    from teehr_core.warehouse import prepare_layer

    data = pa.table({"location_key": ["a"], "geometry": [SQUARE.wkt], "bbox_xmin": [9.0]})
    out = prepare_layer(data, layer_columns())
    assert out["bbox_xmin"].to_pylist() == [0.0]
    assert out["bbox_ymax"].to_pylist() == [1.0]
    assert out["geometry_hash"].to_pylist() == [_one(SQUARE)]
    assert shapely.from_wkb(out["geometry"][0].as_py()).equals(SQUARE)
    # A layer made before geometry_hash existed gets no hash.
    old = [c for c in layer_columns() if c["name"] != "geometry_hash"]
    assert "geometry_hash" not in prepare_layer(data, old).column_names


def test_prepare_layer_reports_every_problem() -> None:
    import pyarrow as pa

    from teehr_core.model.dataset_types import layer_columns
    from teehr_core.warehouse import DataMismatch, prepare_layer

    bowtie = "POLYGON ((0 0, 1 1, 1 0, 0 1, 0 0))"
    data = pa.table({"location_key": ["a", "b", "c"], "geometry": [None, "nope", bowtie]})
    with pytest.raises(DataMismatch) as err:
        prepare_layer(data, layer_columns())
    message = str(err.value)
    assert "1 rows have no geometry: a" in message
    assert "isn't valid WKB/WKT" in message
    assert "invalid geometry" in message
