"""A run split into segments, into a timeseries dataset in one commit.

teehr-icechunk's ``SegmentOutputs`` for v1. Each segment (in a worker process or a child run)
writes its rows as Iceberg data files in the table's location, and the parent commits every
finished segment's files at once, replacing exactly the run's steps (``reference_time`` for a
forecast, else ``value_time``): a run lands whole or not at all, and running it again replaces
rather than duplicates. Rows are checked against the dataset's own columns, so any timeseries
dataset fits, with two assumptions: series keys are location keys (in the dataset's location
layer), and series need no other fields. Today's only user is teehr-icechunk's zonal means (mean
areal values). A write from one process, in batches, uses
:func:`teehr_core.warehouse.ingest.write_timeseries`.

    outputs = TimeseriesOutputs(catalog, "public", "nwm30_forcing_rainrate_hf22", run_id,
                                producer=flow_run, keys=weights_keys)
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from pyarrow import fs
from pyiceberg.exceptions import CommitFailedException
from pyiceberg.expressions import (
    AlwaysFalse,
    And,
    BooleanExpression,
    GreaterThanOrEqual,
    In,
    LessThanOrEqual,
)
from pyiceberg.io.pyarrow import PyArrowFileIO
from pyiceberg.table import Table

from teehr_core.warehouse.conform import DataMismatch, conform, in_key_order
from teehr_core.warehouse.ingest import (
    TIMESERIES,
    TYPE,
    Written,
    any_of,
    check,
    columns_of,
    empty_series_keys,
)
from teehr_core.warehouse.write import (
    PRODUCER,
    RELOAD_EVERY,
    commit_files,
    insert_missing,
    key_columns,
    write_file,
)

if TYPE_CHECKING:
    from pyiceberg.catalog import Catalog

#: Tries at the commit before the run fails: its files are already written.
COMMIT_TRIES = 3


@dataclass
class TimeseriesOutputs:
    """Where a segmented run's rows go: the timeseries dataset ``namespace.name``.

    - ``catalog``: makes the catalog; it must pickle (a module-level function), as worker
      processes and child runs load the table themselves.
    - ``run_id``: names the run's files; a child run is given the parent's.
    - ``attempt``: this writer's attempt at its segments, when a queue hands segments out
      and may hand one to another pod (whose earlier attempt may still be writing): each
      attempt writes to its own folder, and the parent commits the adopted attempt's only.
      0 (one folder per segment) when nothing else can be writing it.
    - ``keys``: the location keys the run computes, added as series at the commit.
    - ``only_keys``: replace only ``keys``' rows in the run's steps (a recompute of some
      polygons; rows for other keys are refused); by default every series' rows there are
      replaced, so a polygon that left the layer leaves none behind.
    - ``step``: the source's step (a repo's ``time_step``): run steps this far apart are
      consecutive, so the rows between them are replaced as one range and files wholly inside
      are dropped, not rewritten. Without it only the run's exact steps are replaced.
    - ``properties``: the commit's lineage (repo and snapshot, grid, layer, weights), with
      ``producer``.

    Rows come in with ``location_key`` and the dataset's other columns; zone-less times are UTC.
    """

    catalog: Callable[[], Catalog]
    namespace: str
    name: str
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    producer: str = ""
    keys: Sequence[str] = ()
    only_keys: bool = False
    step: timedelta | None = None
    properties: dict[str, str] = field(default_factory=dict)
    attempt: int = 0
    adopted: dict[Any, Any] = field(default_factory=dict, repr=False, compare=False)
    attempts: dict[Any, int] = field(default_factory=dict, repr=False, compare=False)
    written: Written | None = field(default=None, repr=False, compare=False)
    _table: Table | None = field(default=None, repr=False, compare=False)
    _loaded: float = field(default=0.0, repr=False, compare=False)
    # A commit was sent and its outcome isn't known (the catalog may have taken it).
    _unsure: bool = field(default=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.only_keys and not self.keys:
            raise ValueError("only_keys needs the keys whose rows are replaced")

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "adopted": {}, "attempts": {}, "_table": None, "_loaded": 0.0}

    def table(self) -> Table:
        """Return the dataset, loaded again once its storage credentials may have expired."""
        if self._table is None or time.monotonic() - self._loaded > RELOAD_EVERY:
            self._table = self.catalog().load_table((self.namespace, self.name))
            self._loaded = time.monotonic()
            if self._table.properties.get(TYPE) != TIMESERIES:
                raise DataMismatch(f"{self.namespace}.{self.name} isn't a timeseries dataset")
        return self._table

    def segment_dir(self, segment: Any, attempt: int | None = None) -> str:
        """Return where an attempt's files of a segment go, under the run's folder.

        The attempt is this writer's unless given; attempt 0 has no suffix.
        """
        folder = (
            f"run-{self.run_id}/segment-{segment.start:%Y%m%dT%H%M%S}-{segment.end:%Y%m%dT%H%M%S}"
        )
        attempt = self.attempt if attempt is None else attempt
        return f"{folder}-a{attempt}" if attempt else folder

    def start(self, segment: Any) -> None:
        """Begin a segment, deleting this attempt's earlier files (a retry in place)."""
        for path in self._files(self.segment_dir(segment)):
            self.table().io.delete(path)

    def add(self, segment: Any, part: int, table: pa.Table) -> None:
        """Check one block's rows and write them as data files, one per month partition."""
        target = self.table()
        rows = table.drop_columns([c for c in ("layer",) if c in table.column_names])
        rows = rows.rename_columns(
            ["series_key" if c == "location_key" else c for c in rows.column_names]
        )
        if self.only_keys:
            keys = pa.array(list(self.keys), pa.string())
            if pc.any(pc.invert(pc.is_in(rows["series_key"], keys))).as_py():
                raise DataMismatch("rows for keys outside keys would add to those series' rows")
        key = key_columns(target)
        typed = conform(rows, columns_of(target), timezone="UTC")
        # teehr-icechunk's kernel makes rows in key order: then no sort, and no key repeats
        if in_key_order(typed, key):
            blank = empty_series_keys(typed)
            if blank:
                raise DataMismatch(f"{blank} rows have an empty series key")
        else:
            typed = check(typed, target).sort_by([(k, "ascending") for k in key])
        if typed.num_rows == 0:
            return
        times = typed[_time_column(target)]
        prefix = f"{self.segment_dir(segment)}/part-{part:05d}"
        if (month := _month(times, "min")) == _month(times, "max"):
            write_file(target, typed, f"{prefix}-{month}.parquet")
            return
        stamps = pc.strftime(times, format="%Y-%m", locale="C")
        for month in pc.unique(stamps).to_pylist():
            write_file(target, typed.filter(pc.equal(stamps, month)), f"{prefix}-{month}.parquet")

    def adopt(self, segment: Any, steps: Any, attempt: int | None = None) -> None:
        """Take a finished segment's files, holding ``steps``, into the commit.

        The files are those of ``attempt``, the one that finished it (this writer's unless given).
        """
        self.adopted[segment] = steps
        self.attempts[segment] = self.attempt if attempt is None else attempt

    def commit(self) -> None:
        """Add the series, then replace the run's steps with the adopted files in one commit."""
        if not self.adopted:
            return
        times = _times(list(self.adopted.values()))
        paths = self._adopted_files()
        commit = {PRODUCER: self.producer, **self.properties}
        for tried in range(COMMIT_TRIES):
            self._table = None  # fresh metadata and credentials
            table = self.table()
            where = _steps_filter(_time_column(table), times, self.step)
            if self.only_keys:
                where = And(where, In(term="series_key", literals=list(self.keys)))
            try:
                added = self._add_series(commit)
                self._unsure = True
                snapshot = commit_files(table, paths, where, commit)
                self._unsure = False
                break
            except CommitFailedException:
                self._unsure = False  # refused: nothing was committed
                if tried == COMMIT_TRIES - 1:
                    raise
        current = table.current_snapshot()
        summary = current.summary if current is not None else None
        months = pc.unique(pc.strftime(times, format="%Y-%m", locale="C")).to_pylist()
        self.written = Written(
            rows=int(summary.get("added-records") or 0) if summary is not None else 0,
            series_added=added,
            batches=len(paths),
            snapshot_id=snapshot,
            months=sorted(months),
        )

    def discard(self) -> None:
        """Delete the run's files that weren't committed, other attempts' included.

        When a commit's outcome isn't known, the adopted files stay: the table may refer to them
        (orphan cleanup removes them if it doesn't).
        """
        committed = self.written or self._unsure
        keep = {self._adopted_dir(s) for s in self.adopted} if committed else set()
        for path in self._files(f"run-{self.run_id}"):
            if not any(f"/{d}/" in path for d in keep):
                self.table().io.delete(path)

    def _adopted_dir(self, segment: Any) -> str:
        return self.segment_dir(segment, self.attempts[segment])

    def _adopted_files(self) -> list[str]:
        """Return the adopted attempts' files.

        A segment whose adopted attempt wrote nothing while another attempt did (a writer and
        its adopter disagreeing on the attempt) is refused: committing it would delete the
        segment's rows and add none.
        """
        found = self._files(f"run-{self.run_id}")
        paths = []
        for segment in self.adopted:
            mine = [p for p in found if f"/{self._adopted_dir(segment)}/" in p]
            base = self.segment_dir(segment, 0)
            if not mine and any(f"/{base}/" in p or f"/{base}-a" in p for p in found):
                raise DataMismatch(
                    f"segment {segment.start}..{segment.end} was adopted as attempt "
                    f"{self.attempts[segment]}, which wrote no files, but another attempt did"
                )
            paths += mine
        return paths

    def _add_series(self, commit: dict[str, str]) -> int:
        table = self.table()
        series_name = table.properties.get("teehr.series_table")
        if not series_name or not self.keys:
            return 0
        series = self.catalog().load_table((self.namespace, series_name))
        keys = pa.array(sorted(set(self.keys)), pa.string())
        new = {"series_key": keys, "location_key": keys}
        layer = table.properties.get("teehr.location_layer")
        if layer:
            new["location_layer"] = pa.array([layer] * len(keys), pa.string())
        return insert_missing(series, conform(pa.table(new), columns_of(series)), commit)

    def _files(self, folder: str) -> list[str]:
        """Return the Parquet files under ``folder`` of the table's data, as full paths."""
        table = self.table()
        if not isinstance(table.io, PyArrowFileIO):
            raise TypeError(f"listing a run's files needs PyArrowFileIO, not {type(table.io)}")
        base = f"{table.metadata.location.rstrip('/')}/data/{folder}"
        scheme, netloc, path = PyArrowFileIO.parse_location(base)
        filesystem = table.io.fs_by_scheme(scheme, netloc)
        selector = fs.FileSelector(path, recursive=True, allow_not_found=True)
        found = filesystem.get_file_info(selector)
        return sorted(base + i.path[len(path):] for i in found
                      if i.type == fs.FileType.File and i.path.endswith(".parquet"))  # fmt: skip


def _time_column(table: Table) -> str:
    """Return the partition column: issue time for forecasts, else value time."""
    names = {f.name for f in table.schema().fields}
    return "reference_time" if "reference_time" in names else "value_time"


def _month(times: pa.ChunkedArray, which: str) -> str:
    """Return the UTC month (YYYY-MM) of the earliest (``"min"``) or latest (``"max"``) time."""
    return str(pc.strftime(pc.min_max(times)[which], format="%Y-%m", locale="C").as_py())


def _times(steps: list[Any]) -> pa.Array:
    """Return the adopted segments' step times (a forecast's issue times), sorted, as UTC."""
    values = []
    for s in steps:
        values.extend(s.get_level_values(0) if hasattr(s, "levels") else s)
    times = pa.array(values)
    if times.type.tz is None:
        times = pc.assume_timezone(times, "UTC")
    return pc.unique(times.cast(pa.timestamp("us", "UTC"))).sort()


def _steps_filter(column: str, times: pa.Array, step: timedelta | None) -> BooleanExpression:
    """Return a filter for rows at ``times``.

    With the source's ``step``, steps that far apart are one range, so files wholly inside are
    dropped, not rewritten; a wider gap (steps not in the run) splits the ranges. Without it,
    only the exact times.
    """
    if len(times) == 0:
        return AlwaysFalse()
    if step is None:
        return In(term=column, literals=[t.isoformat() for t in times.to_pylist()])
    stamps = times.cast(pa.int64()).to_numpy()
    breaks = np.flatnonzero(np.diff(stamps) > step // timedelta(microseconds=1)) + 1
    clauses: list[BooleanExpression] = []
    for run in np.split(np.arange(len(stamps)), breaks):
        lo, hi = times[int(run[0])].as_py(), times[int(run[-1])].as_py()
        clauses.append(And(GreaterThanOrEqual(term=column, value=lo.isoformat()),
                           LessThanOrEqual(term=column, value=hi.isoformat())))  # fmt: skip
    return any_of(clauses)
