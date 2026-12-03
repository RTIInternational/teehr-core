"""Refreshing a timeseries' series inventory: what it holds, per series and month.

An inventory (ADR-0023 in teehr-cloud-core) has a row per series and month (of the timeseries'
partition column: ``reference_time`` for forecasts, else ``value_time``) with its rows, first and
last times and members, and a row per series overall (``month`` null). It's derived from the
timeseries itself, not from its writes, so every writer is covered (an ingest, a load job, a
reload that deletes rows, a hand fix).

A refresh rescans only the months that changed since the last one, found from the source's
metadata (:mod:`teehr_core.warehouse.changes`), whose state it keeps in the inventory's table
properties. With no recorded state, or changes that can't be told, it rescans every month. Then
it replaces the inventory in **one commit**: the unchanged months' rows as they were, the
rescanned months' new rows, and every series' overall row recomputed from its months. A failed
refresh leaves the inventory as it was and its state unchanged, so the next refresh rescans the
same months.

Needs the ``iceberg`` extra.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date

import pyarrow as pa
import pyarrow.compute as pc
from pyiceberg.expressions import AlwaysTrue, And, GreaterThanOrEqual, LessThan
from pyiceberg.table import Table

from teehr_core.model.dataset_types import arrow_schema, inventory_columns
from teehr_core.warehouse.changes import TableState, changes, table_state
from teehr_core.warehouse.ingest import _month_bounds
from teehr_core.warehouse.write import (
    PRODUCER,
    RELOAD_EVERY,
    SOURCE,
    SOURCE_SNAPSHOT,
    replacing,
    write_file,
)

log = logging.getLogger(__name__)

__all__ = ["SOURCE_STATE", "RefreshResult", "refresh_inventory", "time_column"]

#: The inventory table's property holding its source's state at the last refresh (JSON).
SOURCE_STATE = "teehr.source-state"

_SCHEMA = arrow_schema(inventory_columns()[0])


@dataclass
class RefreshResult:
    """What :func:`refresh_inventory` did."""

    #: Whether it committed (False: nothing changed since the last refresh).
    refreshed: bool
    #: The months (``YYYY-MM``) it rescanned.
    months: list[str] = field(default_factory=list)
    #: Why every month was rescanned (None: only the changed ones).
    full: str | None = None
    series: int = 0
    #: The inventory's rows (month and overall).
    rows: int = 0
    source_snapshot: int | None = None
    snapshot_id: int | None = None


def time_column(table: Table) -> str:
    """Return the column a timeseries' months are of.

    The one it's partitioned on (``reference_time`` for forecasts, else ``value_time``), or
    ``value_time`` when it isn't partitioned.
    """
    schema = table.schema()
    for spec_field in table.spec().fields:
        return schema.find_column_name(spec_field.source_id) or "value_time"
    return "value_time"


def _name(table: Table) -> str:
    return ".".join(table.name())


def _month_rows(source: Table, snapshot_id: int, column: str, month: str) -> pa.Table:
    """Return one month's rows of the inventory of ``source``: a row per series.

    Scans only the columns needed, aggregated a batch at a time (memory holds a batch and the
    series).
    """
    names = set(source.schema().column_names)
    has_reference = "reference_time" in names
    has_member = "member" in names
    fields = ["series_key", "value_time"]
    fields += ["reference_time"] if has_reference else []
    fields += ["member"] if has_member else []
    start, end = _month_bounds(month)
    scan = source.scan(
        row_filter=And(
            GreaterThanOrEqual(term=column, value=start.isoformat()),
            LessThan(term=column, value=end.isoformat()),
        ),
        selected_fields=tuple(fields),
        snapshot_id=snapshot_id,
    )
    aggregations = [("value_time", "count"), ("value_time", "min"), ("value_time", "max")]
    if has_reference:
        aggregations += [("reference_time", "min"), ("reference_time", "max")]
    partials: list[pa.Table] = []
    members: list[pa.Table] = []
    for batch in scan.to_arrow_batch_reader():
        data = pa.Table.from_batches([batch])
        if not data.num_rows:
            continue
        partials.append(data.group_by("series_key").aggregate(aggregations))
        if has_member:
            members.append(
                data.select(["series_key", "member"])
                .group_by(["series_key", "member"])
                .aggregate([])
            )
    if not partials:
        return _SCHEMA.empty_table()
    merged = (
        pa.concat_tables(partials)
        .group_by("series_key")
        .aggregate(
            [("value_time_count", "sum"), ("value_time_min", "min"), ("value_time_max", "max")]
            + (
                [("reference_time_min", "min"), ("reference_time_max", "max")]
                if has_reference
                else []
            )
        )
    )
    n = merged.num_rows
    none_time = pa.nulls(n, pa.timestamp("us", "UTC"))
    out = {
        "series_key": merged["series_key"],
        "month": pa.array([date.fromisoformat(f"{month}-01")] * n, pa.date32()),
        "rows": merged["value_time_count_sum"],
        "first_value_time": merged["value_time_min_min"],
        "last_value_time": merged["value_time_max_max"],
        "first_reference_time": (merged["reference_time_min_min"] if has_reference else none_time),
        "last_reference_time": merged["reference_time_max_max"] if has_reference else none_time,
        "members": pa.nulls(n, pa.int32()),
    }
    if has_member:
        distinct = (
            pa.concat_tables(members)
            .group_by(["series_key", "member"])
            .aggregate([])
            .filter(pc.is_valid(pc.field("member")))
            .group_by("series_key")
            .aggregate([("member", "count")])
        )
        counts = dict(
            zip(
                distinct["series_key"].to_pylist(),
                distinct["member_count"].to_pylist(),
                strict=True,
            )
        )
        out["members"] = pa.array(
            [counts.get(k) for k in merged["series_key"].to_pylist()], pa.int32()
        )
    return pa.table(out).cast(_SCHEMA)


def _overall(months: pa.Table) -> pa.Table:
    """Return a row per series (``month`` null) from its month rows."""
    if not months.num_rows:
        return _SCHEMA.empty_table()
    g = months.group_by("series_key").aggregate(
        [
            ("rows", "sum"),
            ("first_value_time", "min"),
            ("last_value_time", "max"),
            ("first_reference_time", "min"),
            ("last_reference_time", "max"),
            ("members", "max"),
        ]
    )
    return pa.table(
        {
            "series_key": g["series_key"],
            "month": pa.nulls(g.num_rows, pa.date32()),
            "rows": g["rows_sum"],
            "first_value_time": g["first_value_time_min"],
            "last_value_time": g["last_value_time_max"],
            "first_reference_time": g["first_reference_time_min"],
            "last_reference_time": g["last_reference_time_max"],
            "members": g["members_max"],
        }
    ).cast(_SCHEMA)


def _recorded(target: Table) -> TableState | None:
    text = target.properties.get(SOURCE_STATE)
    return TableState.from_json(json.loads(text)) if text else None


def refresh_inventory(
    source: Table,
    target: Table,
    *,
    producer: str = "",
    full: bool = False,
    reload: Callable[[Table], Table] | None = None,
    reload_every: float = RELOAD_EVERY,
) -> RefreshResult:
    """Bring ``target``, the inventory of the timeseries ``source``, up to date with it.

    Rescans the months of ``source`` that changed since the state the last refresh recorded
    (every month with ``full``, or when none was recorded or the changes can't be told), at
    ``source``'s current snapshot, and replaces ``target`` in one commit with what it holds then.
    Does nothing when nothing changed. ``reload(table)`` loads a table again from its catalog,
    for fresh storage credentials: every ``reload_every`` seconds, and the target before the
    commit.
    """
    column = time_column(source)
    current = source.current_snapshot()
    snapshot = current.snapshot_id if current is not None else None
    since = None if full else _recorded(target)
    reason: str | None = "asked for" if full else None
    if snapshot is None:
        months: list[str] = []
        reason = reason or "the source has no data"
    else:
        found = changes(source, since, snapshot, column)
        if since is not None and not found.changed:
            log.info("%s: unchanged since the last refresh", _name(target))
            return RefreshResult(refreshed=False, source_snapshot=snapshot)
        if found.unknown is not None:
            reason = reason or found.unknown
        if reason is not None:
            spans = table_state(source, snapshot, column).partitions.values()
            months = sorted({m for _, months_of in spans for m in months_of})
        else:
            months = list(found.months)
    try:
        state = table_state(source, snapshot, column)
        recorded = json.dumps(state.to_json(), separators=(",", ":"))
    except ValueError as exc:  # can't be told now: the next refresh rescans everything
        log.warning("%s: no state recorded (%s)", _name(target), exc)
        recorded = ""

    log.info("%s: rescanning %d month(s) of %s%s", _name(target), len(months), _name(source),
             f" (all: {reason})" if reason else "")  # fmt: skip
    started = loaded = time.monotonic()
    fresh: list[pa.Table] = []
    for month in months:
        if reload is not None and time.monotonic() - loaded > reload_every:
            source, target, loaded = reload(source), reload(target), time.monotonic()
        fresh.append(_month_rows(source, snapshot, column, month))  # type: ignore[arg-type]

    if reason is not None:
        kept = _SCHEMA.empty_table()
    else:
        stored = target.scan().to_arrow().cast(_SCHEMA)
        rescanned = pa.array([date.fromisoformat(f"{m}-01") for m in months], pa.date32())
        kept = stored.filter(
            pc.and_(pc.is_valid(stored["month"]), pc.invert(pc.is_in(stored["month"], rescanned)))
        )
    by_month = pa.concat_tables([kept, *fresh])
    data = pa.concat_tables([by_month, _overall(by_month)]).sort_by(
        [("series_key", "ascending"), ("month", "ascending")]
    )

    properties = {PRODUCER: producer, SOURCE: _name(source), SOURCE_SNAPSHOT: str(snapshot or "")}
    if reload is not None:  # fresh metadata and credentials for the commit
        target = reload(target)
    path = (
        write_file(target, data, f"inventory-{uuid.uuid4().hex[:12]}.parquet")
        if data.num_rows
        else None
    )
    try:
        with replacing(), target.transaction() as tx:
            tx.delete(AlwaysTrue(), snapshot_properties=properties)
            if path is not None:
                tx.add_files([path], snapshot_properties=properties)
            tx.set_properties({SOURCE_STATE: recorded})
    except BaseException:
        if path is not None:
            try:
                target.io.delete(path)
            except Exception:  # best effort: orphan cleanup removes what's left
                log.warning("couldn't delete %s", path)
        raise
    target.refresh()
    committed = target.current_snapshot()
    series = len(pc.unique(data["series_key"])) if data.num_rows else 0
    log.info("%s: %d rows for %d series in %.0fs", _name(target), data.num_rows, series,
             time.monotonic() - started)  # fmt: skip
    return RefreshResult(
        refreshed=True,
        months=months,
        full=reason,
        series=series,
        rows=data.num_rows,
        source_snapshot=snapshot,
        snapshot_id=committed.snapshot_id if committed is not None else None,
    )
