"""refresh_inventory: a timeseries' series inventory, refreshed from what changed in it."""

from datetime import UTC, date, datetime

import pyarrow as pa
import pytest
from pyiceberg.catalog.sql import SqlCatalog

from teehr_core import warehouse as wh
from teehr_core.model.dataset_types import inventory_columns, series_columns, timeseries_columns
from teehr_core.warehouse.ingest import write_timeseries
from teehr_core.warehouse.inventory import SOURCE_STATE, refresh_inventory

TS = pa.timestamp("us", "UTC")


def _create(catalog, name, columns, key, properties, partition=None, sort=None):
    schema = wh.iceberg_schema(columns, key)
    layout = wh.Layout(partition=partition, sort=tuple(sort or key), properties=properties)
    return catalog.create_table(
        ("p", name),
        schema=schema,
        partition_spec=wh.partition_spec(schema, layout.partition),
        sort_order=wh.sort_order(schema, layout.sort),
        properties=wh.table_properties(layout),
    )


def _dataset(catalog, name, optional=(), partition="value_time"):
    columns, key = timeseries_columns(optional, "instant")
    _create(catalog, name, columns, key, {
        "teehr.type": "timeseries", "teehr.unit": "m3/s",
        "teehr.series_table": f"{name}_series",
    }, partition=(partition, "month"))  # fmt: skip
    _create(catalog, f"{name}_series", series_columns(), ["series_key"], {"teehr.type": "series"})
    inv_columns, inv_key = inventory_columns()
    _create(catalog, f"{name}_inventory", inv_columns, inv_key, {"teehr.type": "inventory"},
            sort=("series_key", "month"))  # fmt: skip


@pytest.fixture
def catalog(tmp_path):
    catalog = SqlCatalog("test", uri=f"sqlite:///{tmp_path}/c.db", warehouse=f"file://{tmp_path}/w")
    catalog.create_namespace("p")
    _dataset(catalog, "flow")
    return catalog


def t(month, day, hour=0):
    return datetime(2026, month, day, hour, tzinfo=UTC)


def obs(*items):
    """Rows of (series, value_time)."""
    return pa.table({
        "series_key": [k for k, _ in items],
        "value_time": pa.array([v for _, v in items], TS),
        "value": pa.array([1.0] * len(items), pa.float64()),
    })  # fmt: skip


def write(catalog, name, data, **kw):
    return write_timeseries(catalog, "p", name, data, producer="test", **kw)


def refresh(catalog, name="flow", **kw):
    return refresh_inventory(
        catalog.load_table(("p", name)), catalog.load_table(("p", f"{name}_inventory")), **kw
    )


def inventory(catalog, name="flow"):
    rows = catalog.load_table(("p", f"{name}_inventory")).scan().to_arrow().to_pylist()
    return {(r["series_key"], r["month"]): r for r in rows}


def test_the_first_refresh_reads_every_month(catalog):
    write(catalog, "flow", obs(("a", t(1, 5)), ("a", t(1, 31, 23)), ("a", t(2, 1)), ("b", t(2, 9))))
    done = refresh(catalog, producer="flow-run")
    assert done.refreshed and done.full == "no earlier state to compare with"
    assert done.months == ["2026-01", "2026-02"]
    assert (done.series, done.rows) == (2, 5)  # 3 month rows, 2 overall
    inv = inventory(catalog)
    jan, feb = inv[("a", date(2026, 1, 1))], inv[("a", date(2026, 2, 1))]
    assert (jan["rows"], jan["first_value_time"], jan["last_value_time"]) == (
        2, t(1, 5), t(1, 31, 23),
    )  # fmt: skip
    assert feb["rows"] == 1 and feb["first_reference_time"] is None and feb["members"] is None
    overall = inv[("a", None)]
    assert (overall["rows"], overall["first_value_time"], overall["last_value_time"]) == (
        3, t(1, 5), t(2, 1),
    )  # fmt: skip
    assert inv[("b", None)]["rows"] == 1
    table = catalog.load_table(("p", "flow_inventory"))
    assert table.properties[SOURCE_STATE]
    summary = table.current_snapshot().summary
    assert summary[wh.PRODUCER] == "flow-run" and summary["teehr.source"] == "p.flow"


def test_first_writes_warn_of_nothing(catalog, recwarn):
    # Nothing there to replace yet: the month's first write, the inventory's first build.
    write(catalog, "flow", obs(("a", t(1, 5))), replace_months=True)
    write(catalog, "flow", obs(("a", t(2, 5))))
    refresh(catalog)
    assert not [w for w in recwarn if "did not match" in str(w.message)]


def test_nothing_changed_nothing_done(catalog):
    write(catalog, "flow", obs(("a", t(1, 5))))
    refresh(catalog)
    snapshot = catalog.load_table(("p", "flow_inventory")).current_snapshot().snapshot_id
    assert not refresh(catalog).refreshed
    assert catalog.load_table(("p", "flow_inventory")).current_snapshot().snapshot_id == snapshot


def test_a_write_rescans_only_its_months(catalog):
    write(catalog, "flow", obs(("a", t(1, 5)), ("a", t(2, 1))))
    refresh(catalog)
    write(catalog, "flow", obs(("a", t(2, 20)), ("c", t(2, 21))))
    done = refresh(catalog)
    assert done.refreshed and done.full is None and done.months == ["2026-02"]
    inv = inventory(catalog)
    assert inv[("a", date(2026, 1, 1))]["rows"] == 1  # kept as it was
    assert inv[("a", date(2026, 2, 1))]["rows"] == 2
    assert inv[("a", None)]["rows"] == 3 and inv[("a", None)]["last_value_time"] == t(2, 20)
    assert inv[("c", None)]["rows"] == 1


def test_rows_deleted_leave_the_inventory(catalog):
    write(catalog, "flow", obs(("a", t(1, 5)), ("b", t(1, 6)), ("b", t(2, 6))))
    refresh(catalog)
    # A reload of January without b: b's January rows are gone, its February ones stay.
    write(catalog, "flow", obs(("a", t(1, 5))), replace_months=True)
    done = refresh(catalog)
    assert done.months == ["2026-01"]
    inv = inventory(catalog)
    assert ("b", date(2026, 1, 1)) not in inv
    assert inv[("b", None)]["rows"] == 1 and inv[("b", None)]["first_value_time"] == t(2, 6)


def test_forecasts_by_issue_month_with_members(catalog):
    _dataset(catalog, "fcst", ("reference_time", "member"), partition="reference_time")
    rows = [  # (series, reference_time, value_time, member)
        ("r", t(1, 31, 18), t(2, 1, 6), "1"),
        ("r", t(1, 31, 18), t(2, 1, 6), "2"),
        ("r", t(2, 1, 0), t(2, 1, 6), "1"),
    ]
    write(catalog, "fcst", pa.table({
        "series_key": [r[0] for r in rows],
        "reference_time": pa.array([r[1] for r in rows], TS),
        "value_time": pa.array([r[2] for r in rows], TS),
        "member": [r[3] for r in rows],
        "value": pa.array([1.0] * 3, pa.float64()),
    }))  # fmt: skip
    done = refresh(catalog, "fcst")
    assert done.months == ["2026-01", "2026-02"]  # issue months, not value months
    inv = inventory(catalog, "fcst")
    jan = inv[("r", date(2026, 1, 1))]
    assert (jan["rows"], jan["members"], jan["first_reference_time"]) == (2, 2, t(1, 31, 18))
    assert inv[("r", date(2026, 2, 1))]["members"] == 1
    overall = inv[("r", None)]
    assert (overall["rows"], overall["members"], overall["last_reference_time"]) == (
        3, 2, t(2, 1),
    )  # fmt: skip


def test_an_empty_source_has_an_empty_inventory(catalog):
    done = refresh(catalog)
    assert done.refreshed and done.rows == 0 and done.months == []
    assert inventory(catalog) == {}


def test_full_rescans_every_month(catalog):
    write(catalog, "flow", obs(("a", t(1, 5)), ("a", t(2, 1))))
    refresh(catalog)
    done = refresh(catalog, full=True)
    assert done.refreshed and done.full == "asked for" and done.months == ["2026-01", "2026-02"]
    assert inventory(catalog)[("a", None)]["rows"] == 2
