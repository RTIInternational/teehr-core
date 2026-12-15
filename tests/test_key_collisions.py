"""Native keys collide across datasets: every path that joins on keys must refuse a mix-up.

Keys are the sources' own IDs, so NWM 3.0 and 3.1 share reach IDs, and two observed
datasets can share gauge IDs. Each case pairs correctly with the right datasets (the
control), and must be refused, not paired quietly, with a dataset keyed by another series
table: NWM 3.0's forecast, which reuses NWM 3.1's reach IDs, or another observed dataset's
derived datasets. (Pairing on keys within a layer: test_engine.)
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from teehr_core import derived, engine
from teehr_core.engine import Catalog, Dataset, PlanError
from teehr_core.model.periods import PeriodRegistry
from teehr_core.model.units import UnitRegistry

SPECS = Path(__file__).parent / "specs"
REFUSED = r"series table|location layer|links "
OTHER_OBS = "other_gauges__series"  # another observed dataset's series table: same gauge IDs


@pytest.fixture(scope="module")
def catalog(fixtures_dir: Path, units: UnitRegistry, periods: PeriodRegistry) -> Catalog:
    hydro = Catalog.from_yaml(fixtures_dir / "hydro" / "datasets.yaml", units, periods)
    obs, sr, xw = (
        hydro["usgs_streamflow"],
        hydro["nwm31_short_range"],
        hydro["usgs_nwm31_crosswalk"],
    )
    rows = obs.table
    meta: dict[str, Any] = {"variable": "streamflow", "unit": obs.unit, "statistic": "inst"}

    def built(name: str, kind: str, table: pa.Table, series_table: str | None) -> Dataset:
        return Dataset(name, "auxiliary", table, kind=kind, series_table=series_table, **meta)

    datasets = [
        *hydro,
        # NWM 3.0: the same reach IDs as 3.1, in its own series table, with its own crosswalk.
        replace(sr, name="nwm30_short_range", series_table="nwm30__series"),
        replace(xw, name="usgs_nwm30_crosswalk", right_series_table="nwm30__series"),
    ]
    for owner, suffix in ((obs.series_table, ""), (OTHER_OBS, "_other")):
        datasets += [
            built(f"clim{suffix}", "climatology", derived.climatology(rows), owner),
            built(f"pct{suffix}", "percentiles", derived.percentiles(rows, min_years=0), owner),
            built(f"scale{suffix}", "naive_scale", derived.naive_scale(rows), owner),
        ]
    return Catalog(datasets, hydro.units, hydro.periods)


def spec(secondary: list[dict[str, Any]], relation: str = "usgs_nwm31_crosswalk",
         fields: list[dict[str, Any]] | None = None) -> dict[str, Any]:  # fmt: skip
    base: dict[str, Any] = yaml.safe_load((SPECS / "hydro_by_location.yaml").read_text())
    base["inputs"]["secondary"] = secondary
    base["pair"] = {"relation": relation}
    base["fields"] = fields or []
    base["aggregate"] = [{"group_by": ["primary_series_key", "secondary_dataset"],
                          "metrics": ["count"]}]  # fmt: skip
    return base


SR31 = {"dataset": "nwm31_short_range"}
CASES = {
    # name: (control spec, collision spec)
    "crosswalk, another version's forecast": (
        spec([SR31]),
        spec([{"dataset": "nwm30_short_range"}]),
    ),
    "crosswalk, forecasts of two versions": (
        spec([SR31]),
        spec([SR31, {"dataset": "nwm30_short_range"}]),
    ),
    "persistence like another version's forecast": (
        spec([SR31, {"generate": "persistence", "like": "nwm31_short_range"}]),
        spec([SR31, {"generate": "persistence", "like": "nwm30_short_range"}]),
    ),
    "persistence alone, like another version's forecast": (
        spec([{"generate": "persistence", "like": "nwm31_short_range"}]),
        spec([{"generate": "persistence", "like": "nwm30_short_range"}]),
    ),
    "blend like another version's forecast": (
        spec([SR31, {"generate": "blend", "like": "nwm31_short_range", "from": "clim"}]),
        spec([SR31, {"generate": "blend", "like": "nwm30_short_range", "from": "clim"}]),
    ),
    "blend from another observed dataset's climatology": (
        spec([SR31, {"generate": "blend", "like": "nwm31_short_range", "from": "clim"}]),
        spec([SR31, {"generate": "blend", "like": "nwm31_short_range", "from": "clim_other"}]),
    ),
    "climatology from another observed dataset": (
        spec([SR31, {"generate": "climatology", "from": "clim"}]),
        spec([SR31, {"generate": "climatology", "from": "clim_other"}]),
    ),
    "percentile field from another observed dataset": (
        spec([SR31], fields=[{"name": "p", "fn": "percentile", "from": "pct", "percentile": 50}]),
        spec(
            [SR31],
            fields=[{"name": "p", "fn": "percentile", "from": "pct_other", "percentile": 50}],
        ),
    ),
    "naive scale field from another observed dataset": (
        spec([SR31], fields=[{"name": "s", "fn": "naive_scale", "from": "scale", "lag": "PT1H"}]),
        spec(
            [SR31],
            fields=[{"name": "s", "fn": "naive_scale", "from": "scale_other", "lag": "PT1H"}],
        ),
    ),
}


@pytest.mark.parametrize("case", CASES)
def test_the_right_datasets_pair(catalog: Catalog, case: str) -> None:
    assert engine.evaluate(CASES[case][0], catalog).table.num_rows > 0


@pytest.mark.parametrize("case", CASES)
def test_a_dataset_keyed_elsewhere_is_refused(catalog: Catalog, case: str) -> None:
    with pytest.raises(PlanError, match=REFUSED):
        engine.evaluate(CASES[case][1], catalog)


def test_series_files_of_the_same_name_are_different_series_tables(
    tmp_path: Path, units: UnitRegistry, periods: PeriodRegistry
) -> None:
    """A catalog file's series tables default to their files' paths, so `a/series.parquet`
    and `b/series.parquet` are two series tables, not one."""
    keys = pa.table({"series_key": ["1"]})
    values = pa.table(
        {"series_key": ["1"], "value_time": [datetime(2026, 1, 1, tzinfo=UTC)], "value": [1.0]}
    )
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        pq.write_table(keys, tmp_path / folder / "series.parquet")
        pq.write_table(values, tmp_path / folder / "values.parquet")
    entry = {"role": "observed", "variable": "streamflow", "unit": "m3/s", "statistic": "inst"}
    datasets = {
        f: {**entry, "file": f"{f}/values.parquet", "series_file": f"{f}/series.parquet"}
        for f in ("a", "b")
    }
    (tmp_path / "datasets.yaml").write_text(yaml.safe_dump({"datasets": datasets}))
    loaded = Catalog.from_yaml(tmp_path / "datasets.yaml", units, periods)
    assert [loaded[f].series_table for f in ("a", "b")] == ["a/series", "b/series"]
