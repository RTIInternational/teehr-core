"""TimeseriesOutputs: a segmented run's rows committed once (the loader spike's unit tests)."""

import pickle
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import partial

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pyiceberg.catalog.sql import SqlCatalog
from pyiceberg.exceptions import CommitFailedException

from teehr_core import warehouse as wh
from teehr_core.model.dataset_types import series_columns, timeseries_columns
from teehr_core.warehouse import outputs as out
from teehr_core.warehouse.outputs import TimeseriesOutputs

T0 = datetime(2026, 1, 1)  # zone-less, as teehr-icechunk's steps are (UTC)


@dataclass(frozen=True)
class Segment:
    start: datetime
    end: datetime


def _create(catalog, name, columns, key, properties, partition=None):
    schema = wh.iceberg_schema(columns, key)
    layout = wh.Layout(partition=partition, sort=tuple(key), properties=properties)
    catalog.create_table(
        ("p", name), schema=schema, partition_spec=wh.partition_spec(schema, layout.partition),
        sort_order=wh.sort_order(schema, layout.sort), properties=wh.table_properties(layout),
    )  # fmt: skip


@pytest.fixture
def make_catalog(tmp_path):
    """Makes the catalog (it pickles, as worker processes need); a mean areal dataset in it."""
    make = partial(SqlCatalog, "test", uri=f"sqlite:///{tmp_path}/c.db",
                   warehouse=f"file://{tmp_path}/w")  # fmt: skip
    catalog = make()
    catalog.create_namespace("p")
    columns, key = timeseries_columns([], "hour_ending")
    _create(catalog, "rain", columns, key, {
        "teehr.type": "timeseries", "teehr.series_table": "rain_series",
        "teehr.location_layer": "basins",
    }, partition=("value_time", "month"))  # fmt: skip
    _create(catalog, "rain_series", series_columns(), ["series_key"], {"teehr.type": "series"})
    columns, key = timeseries_columns(["reference_time", "member"], "hour_ending")
    _create(catalog, "gefs", columns, key, {"teehr.type": "timeseries"},
            partition=("reference_time", "month"))  # fmt: skip
    return make


def hours(start, n, every=1):
    return [start + timedelta(hours=h * every) for h in range(n)]


def block(keys, times, value=1.0):
    """A block of zonal rows, as teehr-icechunk's kernel makes them."""
    return pa.table({
        "location_key": [k for t in times for k in keys],
        "value_time": pa.array([t for t in times for _ in keys], pa.timestamp("ns")),
        "value": pa.array([value] * (len(keys) * len(times)), pa.float32()),
    })  # fmt: skip


def run(outputs, segments, keys, value=1.0, fail=()):
    """Run segments as teehr-icechunk's run_mean_areal does: adopt the ones that succeed, commit
    if all did, then discard."""
    try:
        for i, (segment, times) in enumerate(segments):
            outputs.start(segment)
            outputs.add(segment, 0, block(keys, times, value))
            if i in fail:
                continue
            outputs.adopt(segment, times)
        if fail:
            raise RuntimeError("a segment failed")
        outputs.commit()
    finally:
        outputs.discard()


def outputs_for(make, name="rain", **kw):
    return TimeseriesOutputs(make, "p", name, producer="test", **kw)


def stored(make, name="rain"):
    return make().load_table(("p", name)).scan().to_arrow()


def data_files(make, name="rain"):
    table = make().load_table(("p", name))
    return {t.file.file_path for t in table.scan().plan_files()}


def run_files(make, run_id):
    return TimeseriesOutputs(make, "p", "rain", run_id=run_id)._files(f"run-{run_id}")


def test_a_run_commits_once_split_by_month(make_catalog):
    times = hours(datetime(2026, 1, 31, 22), 4)  # two hours in January, two in February
    seg = Segment(times[0], times[-1])
    o = outputs_for(make_catalog, keys=["a", "b"])
    run(o, [(seg, times)], ["a", "b"])
    table = make_catalog().load_table(("p", "rain"))
    assert len(table.snapshots()) == 1
    assert stored(make_catalog).num_rows == 8
    assert len(data_files(make_catalog)) == 2  # one file per month partition
    assert o.written.rows == 8 and o.written.months == ["2026-01", "2026-02"]
    assert o.written.series_added == 2
    assert table.current_snapshot().summary[wh.PRODUCER] == "test"
    series = make_catalog().load_table(("p", "rain_series")).scan().to_arrow().to_pylist()
    assert {(s["series_key"], s["location_key"], s["location_layer"]) for s in series} == {
        ("a", "a", "basins"), ("b", "b", "basins"),
    }  # fmt: skip


def test_times_are_stored_as_utc(make_catalog):
    times = hours(T0, 1)
    run(outputs_for(make_catalog, keys=["a"]), [(Segment(T0, T0), times)], ["a"])
    assert stored(make_catalog)["value_time"][0].as_py() == T0.replace(tzinfo=UTC)


def test_a_rerun_replaces_and_adds_no_series(make_catalog):
    times = hours(T0, 3)
    seg = Segment(times[0], times[-1])
    run(outputs_for(make_catalog, keys=["a"]), [(seg, times)], ["a"], value=1.0)
    again = outputs_for(make_catalog, keys=["a"])
    run(again, [(seg, times)], ["a"], value=2.0)
    assert stored(make_catalog)["value"].to_pylist() == [2.0] * 3
    assert again.written.series_added == 0


def test_a_failed_segment_commits_nothing_and_leaves_no_files(make_catalog):
    first = [(Segment(t, t), [t]) for t in hours(T0, 2)]
    o = outputs_for(make_catalog, keys=["a"])
    with pytest.raises(RuntimeError):
        run(o, first, ["a"], fail={1})
    assert make_catalog().load_table(("p", "rain")).current_snapshot() is None
    assert run_files(make_catalog, o.run_id) == []


def test_a_failed_commit_is_retried(make_catalog, monkeypatch):
    calls = []
    real = out.commit_files

    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise CommitFailedException("conflict")
        return real(*args, **kwargs)

    monkeypatch.setattr(out, "commit_files", flaky)
    times = hours(T0, 2)
    run(outputs_for(make_catalog, keys=["a"]), [(Segment(times[0], times[-1]), times)], ["a"])
    assert len(calls) == 2 and stored(make_catalog).num_rows == 2


def test_a_retried_segment_starts_over(make_catalog):
    times = hours(T0, 2)
    seg = Segment(times[0], times[-1])
    o = outputs_for(make_catalog, keys=["a"])
    o.start(seg)
    o.add(seg, 7, block(["a"], times, 9.0))  # an earlier attempt's part
    run(o, [(seg, times)], ["a"])
    assert stored(make_catalog)["value"].to_pylist() == [1.0, 1.0]


def test_segments_written_elsewhere_are_committed_by_the_parent(make_catalog):
    """Worker processes get a pickled copy; a child run builds its own with the run's id."""
    times = hours(T0, 4)
    segs = [Segment(times[0], times[1]), Segment(times[2], times[3])]
    parent = outputs_for(make_catalog, keys=["a"])
    worker = pickle.loads(pickle.dumps(parent))
    worker.start(segs[0])
    worker.add(segs[0], 0, block(["a"], times[:2]))
    child = outputs_for(make_catalog, keys=["a"], run_id=parent.run_id)
    child.start(segs[1])
    child.add(segs[1], 0, block(["a"], times[2:]))
    parent.adopt(segs[0], times[:2])
    parent.adopt(segs[1], times[2:])
    parent.commit()
    parent.discard()
    assert stored(make_catalog).num_rows == 4


def test_only_the_adopted_attempt_of_a_segment_is_committed(make_catalog):
    """A queue gave the segment to a second pod while the first was still writing it: the
    first's late files are neither committed nor kept."""
    times = hours(T0, 2)
    seg = Segment(times[0], times[-1])
    parent = outputs_for(make_catalog, keys=["a"])
    stale = outputs_for(make_catalog, keys=["a"], run_id=parent.run_id, attempt=1)
    second = outputs_for(make_catalog, keys=["a"], run_id=parent.run_id, attempt=2)
    stale.start(seg)
    second.start(seg)
    second.add(seg, 0, block(["a"], times, 2.0))
    stale.add(seg, 0, block(["a"], times, 9.0))  # after the second attempt started
    parent.adopt(seg, times, attempt=2)
    parent.commit()
    parent.discard()
    assert stored(make_catalog)["value"].to_pylist() == [2.0, 2.0]
    assert not [p for p in run_files(make_catalog, parent.run_id) if "-a1/" in p]


def test_adopting_an_attempt_that_wrote_nothing_is_refused(make_catalog):
    """A writer and its adopter disagreeing on the attempt fails the commit, not the rows."""
    times = hours(T0, 2)
    seg = Segment(times[0], times[-1])
    run(outputs_for(make_catalog, keys=["a"]), [(seg, times)], ["a"], value=1.0)
    parent = outputs_for(make_catalog, keys=["a"])
    parent.start(seg)
    parent.add(seg, 0, block(["a"], times, 2.0))  # written as attempt 0
    parent.adopt(seg, times, attempt=1)
    with pytest.raises(wh.DataMismatch, match="adopted as attempt 1"):
        parent.commit()
    assert stored(make_catalog)["value"].to_pylist() == [1.0, 1.0]


def test_attempt_zero_keeps_one_folder_per_segment(make_catalog):
    seg = Segment(T0, T0 + timedelta(hours=1))
    o = outputs_for(make_catalog, run_id="r")
    assert o.segment_dir(seg) == "run-r/segment-20260101T000000-20260101T010000"
    assert o.segment_dir(seg, 3) == "run-r/segment-20260101T000000-20260101T010000-a3"


def test_segments_within_an_hour_have_their_own_folders(make_catalog):
    o = outputs_for(make_catalog, run_id="r")
    quarter = timedelta(minutes=15)
    assert o.segment_dir(Segment(T0, T0)) != o.segment_dir(Segment(T0 + quarter, T0 + quarter))


def test_a_polygon_that_left_the_layer_leaves_no_rows_in_the_run(make_catalog):
    times = hours(T0, 2)
    seg = Segment(times[0], times[-1])
    run(outputs_for(make_catalog, keys=["a", "c"]), [(seg, times)], ["a", "c"])
    run(outputs_for(make_catalog, keys=["a"]), [(seg, times[:1])], ["a"])  # only the first hour
    rows = stored(make_catalog).to_pylist()
    assert sorted((r["series_key"], r["value_time"].hour) for r in rows) == [
        ("a", 0), ("a", 1), ("c", 1),
    ]  # fmt: skip


def test_a_key_set_recompute_replaces_only_those_keys(make_catalog):
    times = hours(datetime(2026, 1, 31), 48)  # two months
    seg = Segment(times[0], times[-1])
    run(outputs_for(make_catalog, keys=["a", "b"]), [(seg, times)], ["a", "b"], value=1.0)
    o = outputs_for(make_catalog, keys=["b"], only_keys=True)
    run(o, [(seg, times)], ["b"], value=2.0)
    values = {}
    for r in stored(make_catalog).to_pylist():
        values.setdefault(r["series_key"], set()).add(r["value"])
    assert values == {"a": {1.0}, "b": {2.0}}


def test_a_key_set_recompute_refuses_other_keys(make_catalog):
    with pytest.raises(ValueError, match="only_keys needs the keys"):
        outputs_for(make_catalog, only_keys=True)
    seg = Segment(T0, T0)
    o = outputs_for(make_catalog, keys=["b"], only_keys=True)
    o.start(seg)
    with pytest.raises(wh.DataMismatch, match="outside keys"):
        o.add(seg, 0, block(["a", "b"], [T0]))


def test_scattered_steps_touch_only_their_files(make_catalog):
    """A scheduled run of a few revised days drops those days' files, not the month's."""
    days = [Segment(datetime(2026, 1, d), datetime(2026, 1, d, 23)) for d in range(1, 11)]
    run(outputs_for(make_catalog, keys=["a"]), [(s, hours(s.start, 24)) for s in days], ["a"])
    before = data_files(make_catalog)
    assert len(before) == 10
    revised = [days[2], days[6]]
    revise = outputs_for(make_catalog, keys=["a"], step=timedelta(hours=1))
    run(revise, [(s, hours(s.start, 24)) for s in revised], ["a"], value=5.0)
    after = data_files(make_catalog)
    assert len(before & after) == 8 and len(after) == 10
    assert stored(make_catalog).num_rows == 240


@pytest.mark.parametrize("step", [timedelta(hours=1), None])
def test_sparse_steps_leave_the_hours_between(make_catalog, step):
    """A recompute of some hours (e.g. status upgrades) replaces only those hours."""
    times = hours(T0, 12)
    run(outputs_for(make_catalog, keys=["a"]), [(Segment(times[0], times[-1]), times)], ["a"])
    sparse = times[1::4]  # 01:00, 05:00, 09:00
    o = outputs_for(make_catalog, keys=["a"], step=step)
    run(o, [(Segment(sparse[0], sparse[-1]), sparse)], ["a"], value=2.0)
    rows = {r["value_time"].hour: r["value"] for r in stored(make_catalog).to_pylist()}
    assert rows == {h: 2.0 if h in (1, 5, 9) else 1.0 for h in range(12)}


def test_a_commit_of_unknown_outcome_keeps_its_files(make_catalog, monkeypatch):
    """The catalog took the commit but the answer was lost: the files it refers to stay."""
    real = out.commit_files

    def lost(*args, **kwargs):
        real(*args, **kwargs)
        raise ConnectionError("the catalog's answer was lost")

    monkeypatch.setattr(out, "commit_files", lost)
    times = hours(T0, 2)
    with pytest.raises(ConnectionError):
        run(outputs_for(make_catalog, keys=["a"]), [(Segment(times[0], times[-1]), times)], ["a"])
    assert stored(make_catalog).num_rows == 2  # every file the table refers to is there


def test_forecasts_replace_their_issue_times(make_catalog):
    issued = hours(T0, 2, every=6)
    seg = Segment(issued[0], issued[-1])

    def forecast(value):
        return pa.table({
            "location_key": ["a"] * 4,
            "reference_time": pa.array([issued[0]] * 2 + [issued[1]] * 2, pa.timestamp("ns")),
            "value_time": pa.array([t + timedelta(hours=h) for t in issued for h in (3, 6)],
                                   pa.timestamp("ns")),
            "member": ["c00"] * 4,
            "value": [value] * 4,
            "layer": ["basins"] * 4,  # the kernel's, dropped
        })  # fmt: skip

    for value in (1.0, 2.0):
        o = outputs_for(make_catalog, "gefs")
        o.start(seg)
        o.add(seg, 0, forecast(value))
        o.adopt(seg, issued)
        o.commit()
        o.discard()
    assert stored(make_catalog, "gefs")["value"].to_pylist() == [2.0] * 4


def test_rows_that_dont_fit_are_refused(make_catalog):
    seg = Segment(T0, T0)
    o = outputs_for(make_catalog)
    o.start(seg)
    with pytest.raises(wh.DataMismatch, match="not in the dataset"):
        o.add(seg, 0, block(["a"], [T0]).append_column("variable_name", pa.array(["x"])))


def by_key(keys, times, value=1.0):
    """A block of zonal rows in key order (zone by zone), as teehr-icechunk's kernel makes them."""
    return pa.table({
        "location_key": [k for k in keys for _ in times],
        "value_time": pa.array([t for _ in keys for t in times], pa.timestamp("ns")),
        "value": pa.array([value] * (len(keys) * len(times)), pa.float32()),
    })  # fmt: skip


@pytest.mark.parametrize("make_block", [block, by_key])
def test_rows_are_stored_in_key_order_one_file_per_month(make_catalog, make_block):
    times = hours(datetime(2026, 1, 31, 22), 4)  # two hours in January, two in February
    for span, files in ((times[:2], 1), (times, 2)):
        seg = Segment(span[0], span[-1])
        o = outputs_for(make_catalog, keys=["a", "b"])
        o.start(seg)
        o.add(seg, 0, make_block(["a", "b"], span))
        assert len(o._files(o.segment_dir(seg))) == files
        o.discard()
    run(outputs_for(make_catalog, keys=["a", "b"]), [(Segment(times[0], times[-1]), times)],
        ["a", "b"])  # fmt: skip
    assert stored(make_catalog).num_rows == 8
    for path in data_files(make_catalog):
        part = pq.read_table(path.removeprefix("file://"))
        assert wh.in_key_order(part, ["series_key", "value_time"])


@pytest.mark.parametrize("make_block", [block, by_key])
def test_blocks_with_bad_keys_are_refused(make_catalog, make_block):
    seg = Segment(T0, T0)
    o = outputs_for(make_catalog)
    o.start(seg)
    with pytest.raises(wh.DataMismatch, match="empty series key"):
        o.add(seg, 0, make_block(["", "a"], [T0]))
    with pytest.raises(wh.DataMismatch, match="more than once"):
        o.add(seg, 0, make_block(["a", "a"], [T0]))
