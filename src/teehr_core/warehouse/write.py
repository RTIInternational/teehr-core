"""Writes to TEEHR tables: upserts, inserts of missing keys, merges, and one-commit file writes.

Each takes a loaded table and the rows already conformed to it (:func:`~.conform.conform`), and
commits as whoever loaded the table. ``properties`` go into the commit's snapshot summary: who
wrote it (:data:`PRODUCER`) and anything else worth keeping with it (a flow run, a build's
lineage). Catalog errors (a refused commit, a conflict) are PyIceberg's own.
"""

import contextlib
import uuid
import warnings
from collections.abc import Iterator
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pyiceberg.exceptions import CommitFailedException
from pyiceberg.expressions import (
    AlwaysTrue,
    And,
    BooleanExpression,
    GreaterThanOrEqual,
    In,
    LessThanOrEqual,
)
from pyiceberg.table import Table, TableProperties
from pyiceberg.table.upsert_util import create_match_filter

from teehr_core.warehouse.conform import keep_unprovided
from teehr_core.warehouse.layout import LAYOUT_DEFAULTS

#: The snapshot summary property naming who wrote a commit (a user, a flow, a build).
PRODUCER = "teehr.producer"

#: Snapshot summary properties of a commit derived from another table: which, and its snapshot.
SOURCE = "teehr.source"
SOURCE_SNAPSHOT = "teehr.source-snapshot"

#: Seconds a loaded table (and the storage credentials vended with it) is used before a long
#: build given ``reload`` loads it again.
RELOAD_EVERY = 15 * 60


@contextlib.contextmanager
def replacing() -> Iterator[None]:
    """Replace rows without PyIceberg's warning when there were none to replace.

    A delete or overwrite whose filter matches nothing (a first write of a month or key range,
    a first build) is expected here, not a mistake, so its warning is only noise in a flow's log.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Delete operation did not match any records")
        yield


def _snapshot_id(table: Table) -> int | None:
    snapshot = table.current_snapshot()
    return snapshot.snapshot_id if snapshot else None


def key_columns(table: Table) -> list[str]:
    """Return the table's key: its identifier fields, in schema order."""
    schema = table.schema()
    ids = set(schema.identifier_field_ids)
    return [f.name for f in schema.fields if f.field_id in ids]


def key_range(data: pa.Table, key_columns: list[str]) -> BooleanExpression:
    """Return a filter keeping every stored row that could share a key with ``data``.

    The first text key column's values, within each other key column's range (times, dates,
    numbers). Small however many rows ``data`` has (PyIceberg's upsert ORs a clause per row).
    """
    parts: list[BooleanExpression] = []
    listed = False
    for name in key_columns:
        column = data[name]
        kind = column.type
        if pa.types.is_timestamp(kind):  # as microseconds, which Iceberg takes
            column = pc.cast(column.cast(pa.timestamp("us", kind.tz)), pa.int64())
        elif pa.types.is_date32(kind):  # as days
            column = pc.cast(column, pa.int32())
        if pa.types.is_integer(column.type) or pa.types.is_floating(column.type):
            bounds = pc.min_max(column)
            parts += [
                GreaterThanOrEqual(term=name, value=bounds["min"].as_py()),
                LessThanOrEqual(term=name, value=bounds["max"].as_py()),
            ]
        elif not listed and (
            pa.types.is_string(column.type) or pa.types.is_large_string(column.type)
        ):
            parts.append(In(term=name, literals=pc.unique(column).to_pylist()))
            listed = True
    out: BooleanExpression = AlwaysTrue()
    for part in parts:
        out = And(out, part)
    return out


def upsert(table: Table, data: pa.Table, properties: dict[str, str] | None = None) -> int | None:
    """Upsert ``data`` on the table's key, in one commit; return the new snapshot's id.

    The stored rows in its :func:`key_range` that it doesn't replace are kept, and that range is
    overwritten with them and ``data``.
    """
    key = key_columns(table)
    if not key:
        raise ValueError("upsert needs a table with key columns")
    where = key_range(data, key)
    stored = table.scan(row_filter=where).to_arrow()
    rows = data
    if stored.num_rows:
        stored = stored.select(data.column_names).cast(data.schema)
        kept = stored.join(data.select(key), keys=key, join_type="left anti")
        rows = pa.concat_tables([data, kept.select(data.column_names).cast(data.schema)])
    with replacing():
        table.overwrite(rows, overwrite_filter=where, snapshot_properties=properties or {})
    return _snapshot_id(table)


#: Times :func:`insert_missing` checks again after another writer's commit got in first.
INSERT_ATTEMPTS = 10


def _no_retries(table: Table) -> Table:
    """Return a copy of the table whose commit fails on a conflict, without PyIceberg's retry.

    That retry rebases the commit onto the newer snapshot without checking it again. Only this
    copy's properties change; the catalog's don't.
    """
    properties = {**table.metadata.properties, TableProperties.COMMIT_NUM_RETRIES: "0"}
    metadata = table.metadata.model_copy(update={"properties": properties})
    return Table(table.name(), metadata, table.metadata_location, table.io, table.catalog,
                 table.config)  # fmt: skip


def insert_missing(table: Table, data: pa.Table, properties: dict[str, str] | None = None) -> int:
    """Insert the rows whose key isn't in the table yet, leaving existing rows alone.

    Returns how many were inserted (none: no commit). Writers at once (a scheduled ingest
    during a backfill) may find the same keys missing: when another's commit gets in first,
    this one reloads the table and checks again, so a key is inserted once. (PyIceberg's own
    retry would append it again: an append doesn't conflict.)

    Examples
    --------
    >>> insert_missing(series, pa.table({"series_key": ["usgs-01646500"]}))  # doctest: +SKIP
    1
    """
    for attempt in range(INSERT_ATTEMPTS):
        once = _no_retries(table)
        try:
            result = once.upsert(
                data, when_matched_update_all=False, snapshot_properties=properties or {}
            )
            if result.rows_inserted:  # committed: the catalog's metadata, as PyIceberg's own
                table.metadata, table.metadata_location = once.metadata, once.metadata_location
            return result.rows_inserted
        except CommitFailedException:
            if attempt == INSERT_ATTEMPTS - 1:
                raise
            table.refresh()
    raise AssertionError("unreachable")


def merge(
    table: Table,
    data: pa.Table,
    key_columns: list[str],
    provided: list[str],
    properties: dict[str, str] | None = None,
) -> int | None:
    """Upsert where only the ``provided`` columns change; return the new snapshot's id.

    A matched row keeps its current values in the others; a row whose values don't change isn't
    rewritten, and nothing is committed when none do (so setting the same locations each batch
    doesn't look like a change to incremental runs).
    """
    current = table.scan(row_filter=create_match_filter(data, key_columns)).to_arrow()
    table.upsert(
        keep_unprovided(data, current, key_columns, provided),
        snapshot_properties=properties or {},
    )
    return _snapshot_id(table)


def _data_path(table: Table, file_name: str) -> str:
    return f"{table.metadata.location.rstrip('/')}/data/{file_name}"


def _row_group_rows(table: Table) -> int:
    limit = "write.parquet.row-group-limit"
    return int(table.properties.get(limit, LAYOUT_DEFAULTS[limit]))


def write_file(table: Table, data: pa.Table, file_name: str) -> str:
    """Write rows as a Parquet file in the table's data location; return its path.

    The file isn't part of the table until :func:`commit_files` adds it.
    """
    path = _data_path(table, file_name)
    with table.io.new_output(path).create(overwrite=True) as out:
        pq.write_table(data, out, row_group_size=_row_group_rows(table), compression="zstd")
    return path


class FileWriter:
    """Rows written in order as Parquet files of ``rows_per_file`` rows in the table's data folder.

    Each table written fills the open file before the next one starts, so files reach their size
    however small the tables are (e.g. the sorted chunks of a rewrite), and memory holds only the
    table being written. ``paths`` lists every file opened, finished or not; none is part of the
    table until :func:`commit_files` adds it.
    """

    def __init__(self, table: Table, rows_per_file: int) -> None:
        self.table, self.rows_per_file = table, rows_per_file
        self.paths: list[str] = []
        self._schema: pa.Schema | None = None
        self._out: Any = None
        self._writer: pq.ParquetWriter | None = None
        self._rows = 0

    def write(self, data: pa.Table) -> None:
        """Append ``data`` to the open file, starting new files as each fills."""
        if self._schema is not None and data.schema != self._schema:
            data = data.cast(self._schema)
        start = 0
        while start < data.num_rows:
            writer = self._writer or self._open(data.schema)
            take = min(self.rows_per_file - self._rows, data.num_rows - start)
            writer.write_table(data.slice(start, take), row_group_size=_row_group_rows(self.table))
            self._rows += take
            start += take
            if self._rows >= self.rows_per_file:
                self.close()

    def _open(self, schema: pa.Schema) -> pq.ParquetWriter:
        path = _data_path(self.table, f"{uuid.uuid4()}.parquet")
        self.paths.append(path)
        self._schema = schema
        self._out = self.table.io.new_output(path).create(overwrite=True)
        self._writer = pq.ParquetWriter(self._out, schema, compression="zstd")
        self._rows = 0
        return self._writer

    def close(self) -> None:
        """Finish the open file, if any."""
        if self._writer is not None:
            self._writer.close()
            self._out.close()
            self._writer, self._out = None, None

    def __enter__(self) -> "FileWriter":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def commit_files(
    table: Table,
    paths: list[str],
    overwrite_filter: BooleanExpression | None = None,
    properties: dict[str, str] | None = None,
) -> int | None:
    """Replace rows with those of files :func:`write_file` wrote, in one transaction.

    Replaces the rows ``overwrite_filter`` keeps (all, when None). Returns the new snapshot's id.
    A conflicting commit fails (``CommitFailedException``) rather than being rebased by
    PyIceberg's retry, which would keep the other writer's rows beside these.
    """
    once = _no_retries(table)
    with replacing(), once.transaction() as tx:
        tx.delete(overwrite_filter or AlwaysTrue(), snapshot_properties=properties or {})
        if paths:
            tx.add_files(paths, snapshot_properties=properties or {})
    table.metadata, table.metadata_location = once.metadata, once.metadata_location
    return _snapshot_id(table)
