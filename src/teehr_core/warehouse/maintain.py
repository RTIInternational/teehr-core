"""Table maintenance without Spark: lay tables out for reading, and keep them tidy.

Writes land as they come: unsorted, in many small files. For each table this module

- gives it the layout defaults it lacks (:func:`set_layout_properties`);
- rewrites each partition changed since a time, whole and in the table's sort order, at its
  target file and row-group sizes (:func:`partitions_to_rewrite`, :func:`rewrite_partition`);
- expires old snapshots, never the newest few nor one a tag or branch names
  (:func:`expire_snapshots`);
- finds files under the table's location that no metadata refers to: a failed or retried
  write's leftovers, and expired snapshots' files (:func:`find_orphans`), for
  :func:`delete_files` to remove.

Rewrites change no rows. They're made safe against writers at the same time: a partition is read
at one snapshot and replaced in one commit that fails if anything committed in between (then the
written files are deleted and the partition can be tried again), and nothing is committed unless
the rows written equal the rows read. A rewrite's snapshot carries :data:`MAINTENANCE`, so a
partition whose last change was its own rewrite isn't rewritten again.

Incremental runs compare their inputs' live files with recorded state (ADR-0019 in
teehr-cloud-core), so a rewritten partition is recomputed once though unchanged, and expiring
snapshots doesn't affect them.
"""

import logging
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import pyarrow.compute as pc
from pyarrow import fs as pafs
from pyiceberg.exceptions import CommitFailedException
from pyiceberg.expressions import (
    AlwaysTrue,
    And,
    BooleanExpression,
    EqualTo,
    GreaterThanOrEqual,
    LessThan,
    LessThanOrEqual,
)
from pyiceberg.io.pyarrow import PyArrowFileIO
from pyiceberg.table import Table
from pyiceberg.transforms import DayTransform, IdentityTransform, MonthTransform, YearTransform

from teehr_core.warehouse.layout import LAYOUT_DEFAULTS
from teehr_core.warehouse.write import PRODUCER, FileWriter, _no_retries, commit_files

log = logging.getLogger(__name__)

__all__ = [
    "MAINTENANCE",
    "Orphan",
    "PartitionToRewrite",
    "RewriteResult",
    "delete_files",
    "expire_snapshots",
    "find_orphans",
    "partitions_to_rewrite",
    "rewrite_partition",
    "set_layout_properties",
]

#: Snapshot summary property of a commit made by maintenance (its value says which).
MAINTENANCE = "teehr.maintenance"
SORTED_REWRITE = "sorted-rewrite"

#: Values the layout defaults used to have: a table holding one gets the current default.
PAST_DEFAULTS: dict[str, set[str]] = {
    "write.parquet.row-group-size-bytes": {str(8 * 1024**2)},
}

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def set_layout_properties(table: Table) -> list[str]:
    """Give ``table`` the layout defaults it lacks, or holds a past default of.

    Parameters
    ----------
    table : Table
        A loaded table, updated in place.

    Returns
    -------
    list of str
        The property keys set (none: no commit).

    Examples
    --------
    >>> set_layout_properties(catalog.load_table(("public", "usgs_inst_streamflow")))
    ['write.parquet.row-group-limit']
    """
    have = table.properties
    missing = {
        k: v
        for k, v in LAYOUT_DEFAULTS.items()
        if k not in have or have[k] in PAST_DEFAULTS.get(k, ())
    }
    if missing:
        with table.transaction() as tx:
            tx.set_properties(missing)
    return sorted(missing)


@dataclass(frozen=True)
class PartitionToRewrite:
    """One partition to rewrite: what it holds, and a filter keeping its rows.

    ``label`` names it in logs (e.g. ``value_time_month=2026-11``; ``(whole table)``).
    """

    label: str
    filter: BooleanExpression
    rows: int
    bytes: int


def _month_start(months: int) -> datetime:
    year, month = divmod(months, 12)
    return datetime(1970 + year, month + 1, 1, tzinfo=UTC)


def _iso(t: datetime) -> str:
    return t.isoformat()


def _partition_filter(table: Table, values: dict[str, Any]) -> tuple[str, BooleanExpression] | None:
    """Return a label and a row filter for one partition of ``table`` (its current spec).

    None when its transforms aren't ones a filter can be built for.
    """
    spec, schema = table.spec(), table.schema()
    out: BooleanExpression = AlwaysTrue()
    labels = []
    for pf in spec.fields:
        column = schema.find_field(pf.source_id).name
        value = values.get(pf.name)
        if value is None:
            return None
        transform = pf.transform
        if isinstance(transform, MonthTransform):
            start, end = _month_start(value), _month_start(value + 1)
            labels.append(f"{pf.name}={start:%Y-%m}")
        elif isinstance(transform, YearTransform):
            start, end = _month_start(value * 12), _month_start((value + 1) * 12)
            labels.append(f"{pf.name}={start:%Y}")
        elif isinstance(transform, DayTransform):
            start = _EPOCH + timedelta(days=value)
            end = start + timedelta(days=1)
            labels.append(f"{pf.name}={start:%Y-%m-%d}")
        elif isinstance(transform, IdentityTransform):
            out = And(out, EqualTo(term=column, value=value))
            labels.append(f"{pf.name}={value}")
            continue
        else:
            return None
        out = And(
            out,
            And(
                GreaterThanOrEqual(term=column, value=_iso(start)),
                LessThan(term=column, value=_iso(end)),
            ),
        )
    return ", ".join(labels), out


def partitions_to_rewrite(table: Table, since: datetime | None) -> list[PartitionToRewrite]:
    """Return the partitions of ``table`` changed since ``since`` (every one when None).

    A partition whose last change was a rewrite (this module's, or a Spark ``replace``) is laid
    out already and is skipped, unless ``since`` is None: otherwise each run would rewrite what
    the last one did. An unpartitioned table, or one whose partitions can't be filtered on, is one
    partition: the whole table.

    Parameters
    ----------
    table : Table
    since : datetime or None
        Partitions updated at or after this time; None: all.

    Returns
    -------
    list of PartitionToRewrite
        Oldest first; empty when none changed (or the table has no rows).

    Examples
    --------
    >>> [p.label for p in partitions_to_rewrite(table, datetime.now(UTC) - timedelta(days=8))]
    ['value_time_month=2026-11', 'value_time_month=2026-12']
    """
    if table.current_snapshot() is None:
        return []
    parts = table.inspect.partitions().to_pylist()
    snapshots = {s.snapshot_id: s for s in table.metadata.snapshots}

    def rewritten(snapshot_id: int | None) -> bool:
        snapshot = snapshots.get(snapshot_id) if snapshot_id is not None else None
        if snapshot is None or snapshot.summary is None:
            return False
        summary = snapshot.summary
        return summary.get(MAINTENANCE) == SORTED_REWRITE or summary.operation.value == "replace"

    def changed(part: dict[str, Any]) -> bool:
        if since is None:
            return True
        if rewritten(part.get("last_updated_snapshot_id")):
            return False
        updated = part.get("last_updated_at")
        return updated is None or updated.replace(tzinfo=updated.tzinfo or UTC) >= since

    out = []
    whole = PartitionToRewrite(
        "(whole table)",
        AlwaysTrue(),
        sum(p["record_count"] for p in parts),
        sum(p.get("total_data_file_size_in_bytes") or 0 for p in parts),
    )
    for part in parts:
        if not changed(part):
            continue
        values = part.get("partition") or {}
        built = _partition_filter(table, values) if values else None
        if built is None:
            return [whole] if any(changed(p) for p in parts) else []
        label, row_filter = built
        out.append(
            PartitionToRewrite(
                label, row_filter, part["record_count"],
                part.get("total_data_file_size_in_bytes") or 0,
            )
        )  # fmt: skip
    return sorted(out, key=lambda p: p.label)


@dataclass
class RewriteResult:
    """What :func:`rewrite_partition` did."""

    label: str
    rewritten: bool
    rows: int = 0
    files: int = 0
    snapshot_id: int | None = None
    #: Why nothing was rewritten (rewritten False).
    why: str | None = None
    attempts: int = 0


def _sort_columns(table: Table) -> list[str]:
    schema = table.schema()
    return [schema.find_field(f.source_id).name for f in table.sort_order().fields]


def _chunks(table: Table, snapshot_id: int, row_filter: BooleanExpression, first: str,
            rows_per_chunk: int) -> Iterator[BooleanExpression]:  # fmt: skip
    """Yield filters splitting the partition's rows into ranges of the leading sort column.

    Each range ``first`` holds about ``rows_per_chunk`` rows; in order.
    """
    values = (
        table.scan(row_filter=row_filter, selected_fields=(first,), snapshot_id=snapshot_id)
        .to_arrow()
        .column(first)
    )
    counts = pc.value_counts(values)
    ordered = sorted(
        zip(counts.field("values").to_pylist(), counts.field("counts").to_pylist(), strict=True),
        key=lambda vc: (vc[0] is None, vc[0]),
    )
    if any(v is None for v, _ in ordered):
        yield row_filter  # nulls can't be ranged on: the partition in one go
        return
    low, rows = None, 0
    for i, (value, count) in enumerate(ordered):
        if low is None:
            low = value
        rows += count
        if rows >= rows_per_chunk or i == len(ordered) - 1:
            yield And(
                row_filter,
                And(
                    GreaterThanOrEqual(term=first, value=low),
                    LessThanOrEqual(term=first, value=value),
                ),
            )
            low, rows = None, 0


def rewrite_partition(
    table: Table,
    partition: PartitionToRewrite,
    *,
    rows_per_chunk: int = 5_000_000,
    producer: str = "",
    attempts: int = 3,
    reload: Callable[[Table], Table] | None = None,
) -> RewriteResult:
    """Rewrite one partition whole, in the table's sort order, at its target sizes.

    The partition is read at one snapshot, a range of its leading sort column at a time (so
    memory holds about ``rows_per_chunk`` rows), and each range sorted and written in order into
    files of about the table's target file size: a file spans ranges, so compressible tables
    don't get files capped at ``rows_per_chunk`` rows. Then one commit replaces the partition with
    those files. The commit fails if anything committed since the snapshot read, and nothing is
    committed unless the rows written equal the rows read. On a conflict the written files are
    deleted and the partition is read again, up to ``attempts`` times.

    Parameters
    ----------
    table : Table
        A loaded table (its own metadata is updated when the rewrite commits).
    partition : PartitionToRewrite
        From :func:`partitions_to_rewrite`.
    rows_per_chunk : int, default 5_000_000
        Rows read and sorted at once.
    producer : str
        Who rewrote it (:data:`~teehr_core.warehouse.write.PRODUCER`).
    attempts : int, default 3
        Tries, when other writers commit meanwhile.
    reload : callable, optional
        Loads a table again (fresh storage credentials and metadata) before each try.

    Returns
    -------
    RewriteResult

    Examples
    --------
    >>> for part in partitions_to_rewrite(table, since):
    ...     rewrite_partition(table, part, producer="prefect:maintenance")
    """
    sort = _sort_columns(table)
    target = "write.target-file-size-bytes"
    target_bytes = int(table.properties.get(target, LAYOUT_DEFAULTS[target]))
    bytes_per_row = partition.bytes / partition.rows if partition.rows else 0
    rows_per_file = max(int(target_bytes / bytes_per_row), 100_000) if bytes_per_row else 1_000_000
    properties = {MAINTENANCE: SORTED_REWRITE, **({PRODUCER: producer} if producer else {})}
    for attempt in range(1, attempts + 1):
        if reload is not None:
            table = reload(table)
        current = table.current_snapshot()
        if current is None:
            return RewriteResult(
                partition.label, False, why="the table has no rows", attempts=attempt
            )
        snapshot_id = current.snapshot_id
        expected = sum(
            p["record_count"]
            for p in [r for r in table.inspect.partitions(snapshot_id=snapshot_id,
                                                          row_filter=partition.filter).to_pylist()]
        )  # fmt: skip
        written, rows = [], 0
        try:
            ranges = (
                _chunks(table, snapshot_id, partition.filter, sort[0], rows_per_chunk)
                if sort
                else iter([partition.filter])
            )
            with FileWriter(table, rows_per_file) as files:
                written = files.paths
                for chunk_filter in ranges:
                    data = table.scan(row_filter=chunk_filter, snapshot_id=snapshot_id).to_arrow()
                    if sort:
                        data = data.sort_by([(c, "ascending") for c in sort])
                    files.write(data)
                    rows += data.num_rows
            if rows != expected:
                raise _Mismatch(f"read {rows} rows, the partition holds {expected}")
            once = _no_retries(table)
            snapshot = commit_files(once, written, partition.filter, properties)
            table.metadata, table.metadata_location = once.metadata, once.metadata_location
            log.info("%s %s: %d rows in %d files", _name(table), partition.label, rows,
                     len(written))  # fmt: skip
            return RewriteResult(partition.label, True, rows, len(written), snapshot,
                                 attempts=attempt)  # fmt: skip
        except (CommitFailedException, _Mismatch) as exc:
            delete_files(table, written)
            log.warning("%s %s: try %d of %d: %s", _name(table), partition.label, attempt,
                        attempts, exc)  # fmt: skip
            if attempt == attempts:
                return RewriteResult(partition.label, False, why=str(exc), attempts=attempt)
            if reload is None:
                table.refresh()
            time.sleep(min(30, 5 * attempt))
        except Exception:
            delete_files(table, written)
            raise
    raise AssertionError("unreachable")


class _Mismatch(Exception):
    """A partition's rows changed under a rewrite (another writer)."""


def _name(table: Table) -> str:
    return ".".join(table.name()[-2:])


def expire_snapshots(
    table: Table, *, older_than: datetime, keep_last: int = 10, dry_run: bool = False
) -> list[int]:
    """Expire ``table``'s snapshots made before ``older_than``.

    Never the ``keep_last`` newest, the current one, nor any a tag or branch names (a published
    dashboard's data, a run's inputs). Their metadata goes; their files stay until
    :func:`find_orphans` finds them unreferenced.

    Parameters
    ----------
    table : Table
    older_than : datetime
    keep_last : int, default 10
    dry_run : bool, default False
        Say which, expire none.

    Returns
    -------
    list of int
        The snapshot ids expired (or that would be).

    Examples
    --------
    >>> expire_snapshots(table, older_than=datetime.now(UTC) - timedelta(days=30))
    [8143076651250046187, ...]
    """
    snapshots = sorted(table.metadata.snapshots, key=lambda s: s.timestamp_ms, reverse=True)
    protected = {ref.snapshot_id for ref in table.metadata.refs.values()}
    protected |= {s.snapshot_id for s in snapshots[:keep_last]}
    cutoff = older_than.timestamp() * 1000
    doomed = [
        s.snapshot_id
        for s in snapshots
        if s.timestamp_ms < cutoff and s.snapshot_id not in protected
    ]
    if doomed and not dry_run:
        table.maintenance.expire_snapshots().by_ids(doomed).commit()
    return doomed


@dataclass(frozen=True)
class Orphan:
    """A file under a table's location that no metadata refers to."""

    path: str
    bytes: int
    modified: datetime


def _filesystem(table: Table, location: str) -> tuple[pafs.FileSystem, str]:
    """Return a PyArrow filesystem for ``location`` and the location's path in it.

    With the table's (vended) credentials.
    """
    scheme, netloc, path = PyArrowFileIO.parse_location(location, table.io.properties)
    io = table.io if isinstance(table.io, PyArrowFileIO) else PyArrowFileIO(table.io.properties)
    return io._initialize_fs(scheme, netloc), path


def _normalized(path: str) -> str:
    """Return a file's path without its scheme, for comparing listings with metadata.

    ``s3a://`` and ``s3://`` alike, ``file:`` with one slash or three.
    """
    for prefix in ("s3a://", "s3n://", "s3://", "gs://", "file://", "file:"):
        if path.startswith(prefix):
            path = path[len(prefix) :]
            break
    return "/" + path.lstrip("/")


def _referenced(table: Table) -> set[str]:
    """Return every file ``table``'s metadata refers to.

    Every snapshot's data and delete files, manifests and manifest list, and the metadata files
    (current, logged, statistics).
    """
    refs = {table.metadata_location}
    refs |= {entry.metadata_file for entry in table.metadata.metadata_log}
    refs |= {s.manifest_list for s in table.metadata.snapshots if s.manifest_list}
    refs |= {st.statistics_path for st in table.metadata.statistics}
    refs |= {st.statistics_path for st in getattr(table.metadata, "partition_statistics", [])}
    seen: set[str] = set()  # snapshots share most of their manifests: read each once
    for snapshot in table.metadata.snapshots:
        for manifest in snapshot.manifests(table.io):
            if manifest.manifest_path in seen:
                continue
            seen.add(manifest.manifest_path)
            for entry in manifest.fetch_manifest_entry(table.io, discard_deleted=False):
                refs.add(entry.data_file.file_path)
    refs |= seen
    return {_normalized(r) for r in refs if r}


def find_orphans(table: Table, *, older_than: datetime) -> list[Orphan]:
    """Return files under ``table``'s location that no metadata refers to, older than a time.

    The window spares files a write in progress has written but not yet committed. Expire
    snapshots first: their files become orphans once no remaining snapshot refers to them.
    Everything under the table's location is taken to be its own (Polaris gives each table its
    own location), so files a dropped table of the same name left there count as orphans too.

    Parameters
    ----------
    table : Table
    older_than : datetime
        Only files last modified before this.

    Returns
    -------
    list of Orphan
        Sorted by path.

    Examples
    --------
    >>> orphans = find_orphans(table, older_than=datetime.now(UTC) - timedelta(days=3))
    >>> sum(o.bytes for o in orphans)
    1288490188
    """
    referenced = _referenced(table)
    filesystem, root = _filesystem(table, table.metadata.location)
    listing = filesystem.get_file_info(
        pafs.FileSelector(root, recursive=True, allow_not_found=True)
    )
    scheme = (
        table.metadata.location.split("://", 1)[0] + "://"
        if "://" in table.metadata.location
        else ""
    )
    out = []
    for info in listing:
        if info.type != pafs.FileType.File:
            continue
        modified = info.mtime
        if modified is not None and modified.tzinfo is None:
            modified = modified.replace(tzinfo=UTC)
        if modified is None or modified >= older_than:
            continue
        if _normalized(info.path) in referenced:
            continue
        out.append(
            Orphan(f"{scheme}{info.path}" if scheme else info.path, info.size or 0, modified)
        )
    return sorted(out, key=lambda o: o.path)


def delete_files(table: Table, paths: list[str] | list[Orphan]) -> int:
    """Delete files (paths, or :class:`Orphan` s) with the table's credentials; returns how many.

    Examples
    --------
    >>> delete_files(table, find_orphans(table, older_than=cutoff))
    412
    """
    deleted = 0
    for item in paths:
        path = item.path if isinstance(item, Orphan) else item
        try:
            table.io.delete(path)
            deleted += 1
        except FileNotFoundError:
            pass
    return deleted
