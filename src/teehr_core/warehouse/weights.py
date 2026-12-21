"""A layer's coverage weights on a grid, kept in its ``weights`` dataset.

teehr-icechunk's ``WeightsStore`` for v1: teehr-icechunk computes weights (``grid_name``,
``layer``, ``location_key``, ``row``, ``col``, ``fraction_covered``) and reads them back for zonal
means; this keeps them in the weights dataset the control plane registered for that grid and
layer (``GET …/datasets?layer=&grid_name=`` finds it). The grid and layer pick the dataset, so
they aren't columns; each row gets its polygon's ``geometry_hash`` from the layer, so a later
layer revision shows which polygons' weights are stale.

A write replaces the dataset's rows, or with ``only_keys`` just those polygons' rows (a revision:
changed and dropped polygons), never upserts: an upsert would keep cells a shrunk polygon no
longer covers.

    store = WeightsDatasets(catalog, "public", {("nwm_conus_1km", "public.hf22_divides"):
                                                "nwm_conus_1km_hf22_divides_weights"})
"""

from __future__ import annotations

import io
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pyiceberg.expressions import In
from pyiceberg.table import Table

from teehr_core.model.dataset_types import WEIGHTS, WEIGHTS_SORT
from teehr_core.warehouse.conform import DataMismatch, conform
from teehr_core.warehouse.ingest import TYPE, columns_of
from teehr_core.warehouse.layout import LAYOUT_DEFAULTS
from teehr_core.warehouse.write import (
    PRODUCER,
    RELOAD_EVERY,
    SOURCE,
    SOURCE_SNAPSHOT,
    FileWriter,
    commit_files,
)

if TYPE_CHECKING:
    from pyiceberg.catalog import Catalog

#: teehr-icechunk's column names for the grid cell, and v1's.
CELL_COLUMNS = {"row": "grid_row", "col": "grid_col"}
#: Rows measured to size files (bytes per row once written).
SAMPLE_ROWS = 1_000_000


@dataclass
class WeightsDatasets:
    """Weights kept in ``weights`` datasets of ``namespace``.

    - ``catalog``: makes the catalog (a module-level function, so the store pickles).
    - ``names``: each (``grid_name``, layer) pair's weights dataset; the layer as the dataset
      records it (``teehr.layer``: its name, or ``<project>.<name>`` from another project).
    - ``layer_snapshot``: the layer's snapshot the weights were built from, whose hashes they
      get; None: its current one.
    - ``only_keys``: replace only these polygons' rows (a revision's changed and dropped
      polygons); None replaces every row.
    - ``properties``: the commit's lineage (e.g. the method and grid source), with ``producer``;
      the layer and its snapshot are added as the commit's source.
    - ``snapshots``: after a write, each pair's new snapshot (for the write report).
    """

    catalog: Callable[[], Catalog]
    namespace: str
    names: Mapping[tuple[str, str], str]
    producer: str = ""
    layer_snapshot: int | None = None
    only_keys: Sequence[str] | None = None
    properties: dict[str, str] = field(default_factory=dict)
    snapshots: dict[tuple[str, str], int | None] = field(default_factory=dict, compare=False)
    _tables: dict[str, tuple[Table, float]] = field(default_factory=dict, repr=False, compare=False)

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_tables": {}}

    def read(self, grid_name: str, layer: str) -> pa.Table:
        """Return the layer's weights on the grid in teehr-icechunk's columns (empty: none)."""
        table = self._weights(grid_name, layer)
        fields = ("location_key", *CELL_COLUMNS.values(), "fraction_covered")
        data = table.scan(selected_fields=fields).to_arrow()
        back = {v: k for k, v in CELL_COLUMNS.items()}
        data = data.rename_columns([back.get(c, c) for c in data.column_names])
        n = data.num_rows
        data = data.add_column(0, "grid_name", pa.array([grid_name] * n, pa.string()))
        return data.add_column(1, "layer", pa.array([layer] * n, pa.string()))

    def write(self, weights: pa.Table) -> None:
        """Replace the weights of each (grid, layer) in ``weights``, one commit per dataset.

        With ``only_keys``, every named pair is written, so a revision that only drops polygons
        deletes their rows.
        """
        found = weights.group_by(["grid_name", "layer"]).aggregate([]).to_pylist()
        pairs = {(p["grid_name"], p["layer"]) for p in found}
        if self.only_keys is not None:
            pairs |= set(self.names)
        if self.layer_snapshot is not None and len({layer for _, layer in pairs}) > 1:
            raise DataMismatch("layer_snapshot is one layer's: write one layer at a time")
        for grid_name, layer in sorted(pairs):
            mask = pc.and_(pc.equal(weights["grid_name"], grid_name),
                           pc.equal(weights["layer"], layer))  # fmt: skip
            self.snapshots[(grid_name, layer)] = self._write(grid_name, layer, weights.filter(mask))

    def _write(self, grid_name: str, layer: str, weights: pa.Table) -> int | None:
        table = self._weights(grid_name, layer, fresh=True)
        layer_name = _qualified(self.namespace, layer)
        layer_table = self._load(layer_name, fresh=True)
        current = layer_table.current_snapshot()
        snapshot = self.layer_snapshot or (current.snapshot_id if current else None)
        rows = weights.select(["location_key", *CELL_COLUMNS, "fraction_covered"])
        rows = rows.set_column(0, "location_key", pc.cast(rows["location_key"], pa.string()))
        rows = rows.rename_columns([CELL_COLUMNS.get(c, c) for c in rows.column_names])
        rows = rows.join(_hashes(layer_table, snapshot), "location_key", join_type="left outer")
        missing = pc.is_null(rows["geometry_hash"])
        if pc.any(missing).as_py():
            keys = pc.unique(rows.filter(missing)["location_key"]).to_pylist()
            raise DataMismatch(
                f"{len(keys)} weights polygons aren't in layer {layer} or have no "
                f"geometry_hash (e.g. {keys[:5]}): build weights from its current polygons"
            )
        if self.only_keys is not None:
            allowed = pa.array(list(self.only_keys), pa.string())
            if pc.any(pc.invert(pc.is_in(rows["location_key"], allowed))).as_py():
                raise DataMismatch(
                    "Weights rows for polygons outside only_keys would duplicate their rows"
                )
        typed = conform(rows, columns_of(table)).sort_by([(c, "ascending") for c in WEIGHTS_SORT])
        commit = {
            **({PRODUCER: self.producer} if self.producer else {}),
            **self.properties,
            SOURCE: ".".join(layer_name),
            SOURCE_SNAPSHOT: str(snapshot or ""),
        }
        where = None
        if self.only_keys is not None:
            where = In(term="location_key", literals=list(self.only_keys))
        with FileWriter(table, _rows_per_file(table, typed)) as files:
            files.write(typed)
        return commit_files(table, files.paths, where, commit)

    def _weights(self, grid_name: str, layer: str, fresh: bool = False) -> Table:
        """Return the pair's weights dataset, checked to be weights for that grid and layer."""
        name = self.names.get((grid_name, layer))
        if name is None:
            raise DataMismatch(f"No weights dataset is named for layer {layer} on grid {grid_name}")
        table = self._load(_qualified(self.namespace, name), fresh)
        props = table.properties
        if props.get(TYPE) != WEIGHTS:
            raise DataMismatch(f"{name} isn't a weights dataset")
        held = (props.get("teehr.grid_name"), props.get("teehr.layer"))
        if held != (grid_name, layer):
            raise DataMismatch(
                f"{name} holds weights for layer {held[1]} on grid {held[0]}, "
                f"not {layer} on {grid_name}"
            )
        return table

    def _load(self, name: tuple[str, str], fresh: bool = False) -> Table:
        """Return a table, loaded again for a commit or once its credentials may have expired."""
        key = ".".join(name)
        cached = self._tables.get(key)
        if fresh or cached is None or time.monotonic() - cached[1] > RELOAD_EVERY:
            cached = (self.catalog().load_table(name), time.monotonic())
            self._tables[key] = cached
        return cached[0]


def _qualified(namespace: str, name: str) -> tuple[str, str]:
    """Return a dataset reference (``name``, or ``<project>.<name>``) as a table name."""
    other, _, rest = name.rpartition(".")
    return (other, rest) if other else (namespace, name)


def _hashes(layer: Table, snapshot_id: int | None) -> pa.Table:
    """Return each polygon's ``geometry_hash`` in the layer at ``snapshot_id``."""
    if "geometry_hash" not in {f.name for f in layer.schema().fields}:
        raise DataMismatch("The layer has no geometry_hash column: reload it with prepare_layer")
    scan = layer.scan(selected_fields=("location_key", "geometry_hash"), snapshot_id=snapshot_id)
    schema = pa.schema([("location_key", pa.string()), ("geometry_hash", pa.string())])
    return scan.to_arrow().cast(schema)


def _rows_per_file(table: Table, data: pa.Table) -> int:
    """Return rows per file for the table's target file size, from a sample's written size."""
    target = "write.target-file-size-bytes"
    target_bytes = int(table.properties.get(target, LAYOUT_DEFAULTS[target]))
    sample = data.slice(0, SAMPLE_ROWS)
    if not sample.num_rows:
        return 1
    buffer = io.BytesIO()
    pq.write_table(sample, buffer, compression="zstd")
    return max(int(target_bytes * sample.num_rows / buffer.tell()), 100_000)
