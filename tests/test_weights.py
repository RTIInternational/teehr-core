"""WeightsDatasets: teehr-icechunk's weights kept in a v1 weights dataset."""

import pickle
from functools import partial

import pyarrow as pa
import pytest
from pyiceberg.catalog.sql import SqlCatalog

from teehr_core import warehouse as wh
from teehr_core.model.dataset_types import WEIGHTS_SORT, layer_columns, weights_columns
from teehr_core.warehouse.conform import DataMismatch, conform
from teehr_core.warehouse.weights import WeightsDatasets

GRID = "test_grid"
NAMES = {(GRID, "basins"): "basins_weights", (GRID, "public.hucs"): "hucs_weights"}


def _create(catalog, name, columns, key, properties, namespace="p", sort=None):
    schema = wh.iceberg_schema(columns, key)
    layout = wh.Layout(sort=tuple(sort or key), properties=properties)
    return catalog.create_table(
        (namespace, name), schema=schema, sort_order=wh.sort_order(schema, layout.sort),
        properties=wh.table_properties(layout),
    )  # fmt: skip


def _layer_rows(table, hashes):
    """A layer's rows: ``hashes`` maps each location key to its geometry_hash."""
    n = len(hashes)
    bounds = {c: [0.0] * n for c in ("bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax")}
    rows = {"location_key": list(hashes), "geometry": [b"\x00"] * n,
            "geometry_hash": list(hashes.values()), **bounds}  # fmt: skip
    return conform(pa.table(rows), wh.columns_of(table))


def _layer(catalog, name, hashes, namespace="p"):
    columns = layer_columns()
    table = _create(catalog, name, columns, ["location_key"], {"teehr.type": "layer"}, namespace)
    table.append(_layer_rows(table, hashes))


@pytest.fixture
def make_catalog(tmp_path):
    """Makes the catalog: layers basins (p) and hucs (public), and a weights dataset for each."""
    make = partial(SqlCatalog, "test", uri=f"sqlite:///{tmp_path}/c.db",
                   warehouse=f"file://{tmp_path}/w")  # fmt: skip
    catalog = make()
    catalog.create_namespace("p")
    catalog.create_namespace("public")
    _layer(catalog, "basins", {"b1": "h1", "b2": "h2", "b3": "h3"})
    _layer(catalog, "hucs", {"u1": "hu1"}, namespace="public")
    columns, key = weights_columns()
    for (grid, layer), name in NAMES.items():
        properties = {"teehr.type": "weights", "teehr.grid_name": grid, "teehr.layer": layer}
        _create(catalog, name, columns, key, properties, sort=WEIGHTS_SORT)
    return make


def weights(cells, layer="basins", grid=GRID):
    """teehr-icechunk's weights table: ``cells`` is [(location_key, row, col, fraction)]."""
    keys, rows, cols, fractions = zip(*cells, strict=True)
    n = len(cells)
    return pa.table({
        "grid_name": [grid] * n, "layer": [layer] * n, "location_key": list(keys),
        "row": pa.array(rows, pa.int64()), "col": pa.array(cols, pa.int64()),
        "fraction_covered": pa.array(fractions, pa.float32()),
    })  # fmt: skip


def stored(make, name="basins_weights"):
    return (
        make()
        .load_table(("p", name))
        .scan()
        .to_arrow()
        .sort_by([(c, "ascending") for c in WEIGHTS_SORT])
    )


def test_write_stores_v1_columns_with_hashes_sorted(make_catalog):
    store = WeightsDatasets(make_catalog, "p", NAMES, producer="test")
    store.write(weights([("b2", 1, 1, 0.5), ("b1", 0, 1, 1.0), ("b1", 0, 0, 0.25)]))
    rows = stored(make_catalog)
    assert rows.column_names == ["location_key", "grid_row", "grid_col", "fraction_covered",
                                 "geometry_hash"]  # fmt: skip
    assert [tuple(r.values()) for r in rows.to_pylist()] == [
        ("b1", 0, 0, 0.25, "h1"), ("b1", 0, 1, 1.0, "h1"), ("b2", 1, 1, 0.5, "h2"),
    ]  # fmt: skip
    summary = make_catalog().load_table(("p", "basins_weights")).current_snapshot().summary
    layer_snapshot = make_catalog().load_table(("p", "basins")).current_snapshot().snapshot_id
    assert summary["teehr.producer"] == "test"
    assert summary["teehr.source"] == "p.basins"
    assert summary["teehr.source-snapshot"] == str(layer_snapshot)
    assert store.snapshots[(GRID, "basins")] is not None


def test_read_returns_teehr_icechunk_columns(make_catalog):
    store = WeightsDatasets(make_catalog, "p", NAMES)
    assert store.read(GRID, "basins").num_rows == 0
    written = weights([("b1", 0, 0, 1.0), ("b2", 3, 4, 0.5)])
    store.write(written)
    back = store.read(GRID, "basins").sort_by("location_key")
    assert back.column_names == written.column_names
    assert back.to_pylist() == written.to_pylist()


def test_a_rewrite_replaces_every_row(make_catalog):
    store = WeightsDatasets(make_catalog, "p", NAMES)
    store.write(weights([("b1", 0, 0, 1.0), ("b1", 0, 1, 1.0), ("b2", 1, 1, 1.0)]))
    store.write(weights([("b1", 0, 0, 0.5)]))  # b1 shrank, b2 left the build
    assert stored(make_catalog)["location_key"].to_pylist() == ["b1"]


def test_only_keys_replaces_just_those_polygons(make_catalog):
    WeightsDatasets(make_catalog, "p", NAMES).write(
        weights([("b1", 0, 0, 1.0), ("b1", 0, 1, 1.0), ("b2", 1, 1, 1.0), ("b3", 2, 2, 1.0)])
    )
    revision = WeightsDatasets(make_catalog, "p", NAMES, only_keys=["b1", "b3"])  # b3 dropped
    revision.write(weights([("b1", 0, 0, 0.5)]))
    rows = stored(make_catalog).select(["location_key", "grid_col", "fraction_covered"]).to_pylist()
    assert rows == [
        {"location_key": "b1", "grid_col": 0, "fraction_covered": 0.5},
        {"location_key": "b2", "grid_col": 1, "fraction_covered": 1.0},
    ]
    with pytest.raises(DataMismatch, match="outside only_keys"):
        revision.write(weights([("b2", 1, 1, 0.5)]))


def test_a_revision_that_only_drops_polygons_deletes_their_rows(make_catalog):
    WeightsDatasets(make_catalog, "p", NAMES).write(weights([("b1", 0, 0, 1.0), ("b3", 2, 2, 1.0)]))
    none = weights([("b3", 2, 2, 1.0)]).slice(0, 0)
    WeightsDatasets(make_catalog, "p", NAMES, only_keys=["b3"]).write(none)
    assert stored(make_catalog)["location_key"].to_pylist() == ["b1"]


def test_a_layer_snapshot_is_one_layers(make_catalog):
    store = WeightsDatasets(make_catalog, "p", NAMES, layer_snapshot=1)
    both = pa.concat_tables([weights([("b1", 0, 0, 1.0)]),
                             weights([("u1", 0, 0, 1.0)], layer="public.hucs")])  # fmt: skip
    with pytest.raises(DataMismatch, match="one layer at a time"):
        store.write(both)


def test_a_layer_in_another_project(make_catalog):
    store = WeightsDatasets(make_catalog, "p", NAMES)
    store.write(weights([("u1", 0, 0, 1.0)], layer="public.hucs"))
    rows = stored(make_catalog, "hucs_weights")
    assert rows["geometry_hash"].to_pylist() == ["hu1"]
    summary = make_catalog().load_table(("p", "hucs_weights")).current_snapshot().summary
    assert summary["teehr.source"] == "public.hucs"


def test_polygons_not_in_the_layer_are_refused(make_catalog):
    store = WeightsDatasets(make_catalog, "p", NAMES)
    with pytest.raises(DataMismatch, match="aren't in layer basins"):
        store.write(weights([("b1", 0, 0, 1.0), ("gone", 0, 1, 1.0)]))
    assert stored(make_catalog).num_rows == 0


def test_the_dataset_must_be_the_pairs_weights(make_catalog):
    with pytest.raises(DataMismatch, match="No weights dataset is named"):
        WeightsDatasets(make_catalog, "p", NAMES).write(weights([("b1", 0, 0, 1.0)], grid="other"))
    crossed = {(GRID, "basins"): "hucs_weights"}
    with pytest.raises(DataMismatch, match=r"holds weights for layer public\.hucs"):
        WeightsDatasets(make_catalog, "p", crossed).write(weights([("b1", 0, 0, 1.0)]))


def test_the_store_pickles(make_catalog):
    store = WeightsDatasets(make_catalog, "p", NAMES)
    store.read(GRID, "basins")
    copy = pickle.loads(pickle.dumps(store))
    assert copy.read(GRID, "basins").num_rows == 0


def test_hashes_come_from_the_layer_snapshot_built_from(make_catalog):
    layer = make_catalog().load_table(("p", "basins"))
    built_from = layer.current_snapshot().snapshot_id
    layer.overwrite(_layer_rows(layer, {"b1": "new"}))  # changed after the build
    store = WeightsDatasets(make_catalog, "p", NAMES, layer_snapshot=built_from)
    store.write(weights([("b1", 0, 0, 1.0), ("b2", 0, 1, 1.0)]))
    assert stored(make_catalog)["geometry_hash"].to_pylist() == ["h1", "h2"]
    summary = make_catalog().load_table(("p", "basins_weights")).current_snapshot().summary
    assert summary["teehr.source-snapshot"] == str(built_from)
