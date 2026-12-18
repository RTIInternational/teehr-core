"""Table maintenance without Spark: layout properties, sorted rewrites, snapshot expiry, orphans."""

import os
from datetime import UTC, datetime, timedelta

import pyarrow as pa
import pytest
from pyiceberg.catalog.sql import SqlCatalog

from teehr_core import warehouse as wh
from teehr_core.model.dataset_types import timeseries_columns
from teehr_core.warehouse import maintain
from teehr_core.warehouse.maintain import (
    MAINTENANCE,
    delete_files,
    expire_snapshots,
    find_orphans,
    partitions_to_rewrite,
    rewrite_partition,
    set_layout_properties,
)

JAN, FEB = datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 2, 1, tzinfo=UTC)
COLUMNS, KEY = timeseries_columns([], "instant")


@pytest.fixture
def table(tmp_path):
    """A month-partitioned timeseries, sorted by series then time."""
    catalog = SqlCatalog("t", uri=f"sqlite:///{tmp_path}/c.db", warehouse=f"file://{tmp_path}/w")
    catalog.create_namespace("p")
    schema = wh.iceberg_schema(COLUMNS, KEY)
    layout = wh.Layout(partition=("value_time", "month"), sort=("series_key", "value_time"))
    return catalog.create_table(
        ("p", "flow"),
        schema=schema,
        partition_spec=wh.partition_spec(schema, layout.partition),
        sort_order=wh.sort_order(schema, layout.sort),
        properties=wh.table_properties(layout),
    )


def rows(keys, start, hours, value=1.0):
    """Every key at each hour from ``start``, in a deliberately unsorted order."""
    items = [(k, start + timedelta(hours=h)) for h in range(hours) for k in reversed(keys)]
    data = pa.table(
        {
            "series_key": [k for k, _ in items],
            "value_time": pa.array([t for _, t in items], pa.timestamp("us", "UTC")),
            "value": pa.array([value] * len(items), pa.float64()),
        }
    )
    return wh.conform(data, COLUMNS)


def everything(table):
    data = table.scan().to_arrow()
    return sorted(zip(data["series_key"].to_pylist(), data["value_time"].to_pylist(), strict=True))


def files_of(table, month):
    files = table.inspect.files().to_pylist()
    return {f["file_path"] for f in files if f["partition"]["value_time_month"] == month}


def months_since_epoch(t):
    return (t.year - 1970) * 12 + t.month - 1


def test_layout_defaults_are_set_once(table):
    with table.transaction() as tx:
        tx.remove_properties("write.parquet.row-group-limit")
        tx.set_properties(
            {"write.parquet.row-group-size-bytes": str(8 * 1024**2)}
        )  # a past default
    assert set_layout_properties(table) == [
        "write.parquet.row-group-limit",
        "write.parquet.row-group-size-bytes",
    ]
    assert table.properties["write.parquet.row-group-size-bytes"] == str(1024**2)
    assert set_layout_properties(table) == []


def test_changed_partitions_skip_their_own_rewrite(table):
    assert partitions_to_rewrite(table, None) == []  # no rows yet
    table.append(rows(["a", "b"], JAN, 3))
    table.append(rows(["a", "b"], FEB, 3))
    recent = datetime.now(UTC) - timedelta(days=1)
    labels = [p.label for p in partitions_to_rewrite(table, recent)]
    assert labels == ["value_time_month=2026-01", "value_time_month=2026-02"]
    assert partitions_to_rewrite(table, datetime.now(UTC) + timedelta(days=1)) == []

    (january, _) = partitions_to_rewrite(table, recent)
    assert rewrite_partition(table, january).rewritten
    assert [p.label for p in partitions_to_rewrite(table, recent)] == ["value_time_month=2026-02"]
    assert len(partitions_to_rewrite(table, None)) == 2  # every partition, rewritten or not

    table.append(rows(["c"], JAN, 1))  # written again since: rewrite it again
    labels = [p.label for p in partitions_to_rewrite(table, recent)]
    assert labels == ["value_time_month=2026-01", "value_time_month=2026-02"]


@pytest.mark.parametrize("rows_per_chunk", [5_000_000, 2])
def test_a_rewrite_keeps_every_row_sorted_and_leaves_other_partitions(table, rows_per_chunk):
    for start in (JAN, JAN + timedelta(days=3), FEB):
        table.append(rows(["c", "a", "b"], start, 4))
    before = everything(table)
    february = files_of(table, months_since_epoch(FEB))
    january = next(p for p in partitions_to_rewrite(table, None) if "2026-01" in p.label)

    result = rewrite_partition(table, january, rows_per_chunk=rows_per_chunk, producer="test")
    assert result.rewritten and result.rows == 24 and result.attempts == 1
    assert result.files == 1  # a file spans chunks: small chunks don't make small files
    assert everything(table) == before
    assert files_of(table, months_since_epoch(FEB)) == february  # untouched
    rewritten = table.scan(row_filter=january.filter).to_arrow()
    keys = list(zip(rewritten["series_key"].to_pylist(), rewritten["value_time"].to_pylist(),
                    strict=True))  # fmt: skip
    assert keys == sorted(keys)  # in the table's sort order
    summary = table.current_snapshot().summary
    assert summary[MAINTENANCE] == "sorted-rewrite" and summary["teehr.producer"] == "test"


def test_a_write_during_a_rewrite_is_never_lost(table, monkeypatch):
    table.append(rows(["a", "b"], JAN, 4))
    january = partitions_to_rewrite(table, None)[0]
    write = maintain.FileWriter.write
    interrupted = []

    def meanwhile(files, data):  # another writer commits while the rewrite writes its files
        if not interrupted:
            interrupted.append(True)
            other = files.table.catalog.load_table(files.table.name())
            other.append(rows(["z"], JAN, 2))
        return write(files, data)

    monkeypatch.setattr(maintain.FileWriter, "write", meanwhile)
    monkeypatch.setattr(maintain.time, "sleep", lambda s: None)
    result = rewrite_partition(table, january)
    assert result.rewritten and result.attempts == 2  # the first commit was refused
    assert ("z", JAN) in everything(table) and len(everything(table)) == 10
    leftovers = find_orphans(table, older_than=datetime.now(UTC) + timedelta(days=1))
    assert not [o for o in leftovers if o.path.endswith(".parquet")]  # its files were deleted


def test_a_rewrite_that_would_lose_rows_commits_nothing(table, monkeypatch):
    table.append(rows(["a", "b"], JAN, 4))
    january = partitions_to_rewrite(table, None)[0]
    snapshot = table.current_snapshot().snapshot_id
    monkeypatch.setattr(maintain.time, "sleep", lambda s: None)
    monkeypatch.setattr(maintain.FileWriter, "write",
                        lambda files, data: pytest.fail("no rows to write"))  # fmt: skip
    monkeypatch.setattr(maintain, "_chunks", lambda *a, **k: iter([]))  # reads nothing
    result = rewrite_partition(table, january, attempts=2)
    assert not result.rewritten and "read 0 rows" in result.why
    assert table.current_snapshot().snapshot_id == snapshot


def test_expiry_keeps_the_newest_and_tagged_snapshots(table):
    for i in range(5):
        table.append(rows(["a"], JAN + timedelta(days=i), 1))
    ids = [s.snapshot_id for s in sorted(table.metadata.snapshots, key=lambda s: s.timestamp_ms)]
    table.manage_snapshots().create_tag(ids[0], "published").commit()
    later = datetime.now(UTC) + timedelta(seconds=1)

    assert set(expire_snapshots(table, older_than=later, keep_last=2, dry_run=True)) == set(
        ids[1:3]
    )
    assert len(table.metadata.snapshots) == 5  # a dry run expires nothing
    assert set(expire_snapshots(table, older_than=later, keep_last=2)) == set(ids[1:3])
    assert {s.snapshot_id for s in table.metadata.snapshots} == {ids[0], ids[3], ids[4]}
    assert len(everything(table)) == 5
    assert expire_snapshots(table, older_than=datetime(2000, 1, 1, tzinfo=UTC)) == []


def test_orphans_are_unreferenced_old_files_only(table):
    table.append(rows(["a", "b"], JAN, 4))
    location = table.metadata.location.removeprefix("file://")
    stray, fresh = f"{location}/data/stray.parquet", f"{location}/data/fresh.parquet"
    for path in (stray, fresh):
        with open(path, "wb") as f:
            f.write(b"not a table file")
    old = (datetime.now(UTC) - timedelta(days=5)).timestamp()
    os.utime(stray, (old, old))
    cutoff = datetime.now(UTC) - timedelta(days=3)

    found = find_orphans(table, older_than=cutoff)
    assert [o.path.rsplit("/", 1)[-1] for o in found] == ["stray.parquet"]
    assert found[0].bytes == len(b"not a table file")
    assert delete_files(table, found) == 1 and not os.path.exists(stray)
    assert os.path.exists(fresh) and len(everything(table)) == 8


def test_expired_snapshots_files_become_orphans(table):
    table.append(rows(["a", "b"], JAN, 4))
    original = files_of(table, months_since_epoch(JAN))
    rewrite_partition(table, partitions_to_rewrite(table, None)[0])
    now = datetime.now(UTC) + timedelta(seconds=1)
    assert not find_orphans(table, older_than=now)  # still the first snapshot's
    expire_snapshots(table, older_than=now, keep_last=1)
    orphans = {o.path for o in find_orphans(table, older_than=now)}
    assert {maintain._normalized(p) for p in original} <= {maintain._normalized(p) for p in orphans}
    delete_files(table, list(orphans))
    assert len(everything(table)) == 8
