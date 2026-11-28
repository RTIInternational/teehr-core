"""teehr_core.fetch.nrds against files shaped like the DataStream's t-route output (no network)."""

import io
import os
import urllib.error
from datetime import UTC, datetime, timedelta

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from teehr_core.fetch import nrds

DAY = datetime(2026, 11, 27, tzinfo=UTC)
ROOT = f"outputs/cfe_nom/{nrds.HYDROFABRIC}/ngen.20261127"


def troute(first, flows, ids=(101, 202, 303)):
    """A t-route output file's bytes: hourly ``flows`` per id (rows of values) from ``first``."""
    rows = {"feature_id": [], "time": [], "type": [], "flow": [], "velocity": []}
    for fid, values in zip(ids, flows, strict=True):
        for i, value in enumerate(values):
            rows["feature_id"].append(fid)
            rows["time"].append((first + timedelta(hours=i)).replace(tzinfo=None))
            rows["type"].append("wb")
            rows["flow"].append(value)
            rows["velocity"].append(1.0)
    table = pa.table({**rows, "time": pa.array(rows["time"], pa.timestamp("ns")),
                      "flow": pa.array(rows["flow"], pa.float32())})  # fmt: skip
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


@pytest.fixture
def bucket(monkeypatch):
    """A fake bucket: object key -> bytes; listing by prefix."""
    objects: dict[str, bytes] = {}

    def get(url):
        key = url.removeprefix(f"{nrds.URL}/")
        if key not in objects:
            raise urllib.error.HTTPError(url, 404, "Not Found", None, None)  # type: ignore[arg-type]
        return objects[key]

    monkeypatch.setattr(nrds, "_get", get)
    monkeypatch.setattr(
        nrds, "_list", lambda prefix: sorted(k for k in objects if k.startswith(prefix))
    )
    return objects


def short(hour, vpu="VPU_01", first=None):
    stamp = DAY + timedelta(hours=hour + 1)
    return (f"{ROOT}/short_range/{hour:02d}/{vpu}/ngen-run/outputs/troute/"
            f"troute_output_{stamp:%Y%m%d%H%M}.parquet")  # fmt: skip


def test_parse_keys():
    sr = nrds.parse(short(23))
    assert sr is not None and sr.member is None and sr.vpu == "VPU_01"
    assert sr.reference_time == DAY + timedelta(hours=23)
    mr = nrds.parse(f"{ROOT}/medium_range/06/1/VPU_03N/ngen-run/outputs/troute/"
                    "troute_output_202611300700.parquet")  # fmt: skip
    assert mr is not None and mr.member == "1" and mr.vpu == "VPU_03N"
    assert mr.reference_time == DAY + timedelta(hours=6)
    assert nrds.parse(f"{ROOT}/short_range/00/VPU_01/datastream-metadata/execution.json") is None


def test_files_list_the_window_and_the_member(bucket):
    for hour in (0, 1, 23):
        for vpu in ("VPU_01", "VPU_02"):
            bucket[short(hour, vpu)] = b""
    bucket[f"{ROOT}/short_range/00/VPU_01/datastream-metadata/execution.json"] = b"{}"
    for member in ("1", "2"):
        bucket[f"{ROOT}/medium_range/00/{member}/VPU_01/ngen-run/outputs/troute/"
               "troute_output_202611270100.parquet"] = b""  # fmt: skip
    got = nrds.files("cfe_nom", "short_range", DAY + timedelta(hours=1), DAY + timedelta(hours=23))
    assert [(f.reference_time.hour, f.vpu) for f in got] == [
        (1, "VPU_01"), (1, "VPU_02"), (23, "VPU_01"), (23, "VPU_02")]  # fmt: skip
    medium = nrds.files("cfe_nom", "medium_range", DAY, DAY + timedelta(hours=23))
    assert [f.member for f in medium] == ["1"]
    with pytest.raises(ValueError, match="unknown configuration"):
        nrds.files("cfe_nom", "analysis_assim", DAY, DAY)


def test_rows_at_the_reaches_keep_the_files_times(bucket):
    first = DAY + timedelta(hours=2)  # t-route's first time: two hours after the cycle
    bucket[short(0)] = troute(first, [[1.5, 2.5], [None, 3.5], [float("nan"), 4.0]])
    bucket[short(0, "VPU_02")] = troute(first, [[9.0, 9.0]], ids=(404,))
    found = nrds.files("cfe_nom", "short_range", DAY, DAY)
    rows = pa.concat_tables(nrds.read_points(found, ["nrds22-101", "nrds22-303", 404, 999]))
    got = sorted((r["series_key"], r["value_time"], r["value"]) for r in rows.to_pylist())
    assert got == [
        ("nrds22-101", first, 1.5), ("nrds22-101", first + timedelta(hours=1), 2.5),
        ("nrds22-303", first + timedelta(hours=1), 4.0),
        ("nrds22-404", first, 9.0), ("nrds22-404", first + timedelta(hours=1), 9.0),
    ]  # fmt: skip
    assert set(rows["reference_time"].to_pylist()) == {DAY}


def test_a_file_gone_is_skipped(bucket):
    found = [nrds.parse(short(0)), nrds.parse(short(1))]
    bucket[short(1)] = troute(DAY + timedelta(hours=3), [[1.0]], ids=(101,))
    rows = list(nrds.read_points(found, [101]))
    assert sum(t.num_rows for t in rows) == 1


@pytest.mark.skipif(not os.environ.get("TEEHR_LIVE_NRDS"), reason="set TEEHR_LIVE_NRDS=1")
def test_live_files():
    day = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)
    found = nrds.files("cfe_nom", "short_range", day, day + timedelta(hours=1))
    assert {f.reference_time for f in found} == {day, day + timedelta(hours=1)}
    first = next(nrds.read_points(found[:1], [278, 279, 280, 281, 282]))
    assert first.num_rows and set(first["reference_time"].to_pylist()) == {day}
