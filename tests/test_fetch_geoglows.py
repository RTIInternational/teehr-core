"""teehr_core.fetch.geoglows against zarrs shaped like GEOGLOWS v2's forecasts (no network)."""

import json
import logging
import os
import urllib.error
from datetime import UTC, datetime, timedelta

import numpy as np
import pyarrow as pa
import pytest

pytest.importorskip("numcodecs")

import numcodecs

from teehr_core.fetch import geoglows

DAY = datetime(2026, 12, 22, tzinfo=UTC)
NAME = "2026122200.zarr"
#: Not sorted, as in the bucket; chunks of 2 along rivid, the last one padded.
RIVIDS = [710000003, 710000001, 710000005, 710000002, 710000004]
OFFSETS = [0, 3600, 7200]  # seconds
MEMBERS = [1, 2, 52]
BLOSC = {"id": "blosc", "cname": "zstd", "clevel": 3, "shuffle": 2, "blocksize": 0}


def qout_values():
    """``Qout[member, time, river]``: member * 1000 + river position * 10 + time; member 52's
    last time NaN, and the third river all NaN for member 52."""
    q = np.zeros((len(MEMBERS), len(OFFSETS), len(RIVIDS)), np.float32)
    for m, member in enumerate(MEMBERS):
        for t in range(len(OFFSETS)):
            for r in range(len(RIVIDS)):
                q[m, t, r] = member * 1000 + r * 10 + t
    q[2, 2, :] = np.nan
    q[2, :, 2] = np.nan
    return q


def zarr(objects, name=NAME, q=None, dims=("ensemble", "time", "rivid"), units="m3 s-1"):
    """Write a forecast zarr (v2, consolidated) into ``objects``: key -> bytes."""
    q = qout_values() if q is None else q
    codec = numcodecs.get_codec(BLOSC)
    step = 2

    def array(path, values, chunks, dtype, attrs):
        values = np.asarray(values, dtype)
        meta = {"chunks": list(chunks), "compressor": BLOSC, "dtype": np.dtype(dtype).str,
                "fill_value": None, "filters": None, "order": "C",
                "shape": list(values.shape), "zarr_format": 2}  # fmt: skip
        n = -(-values.shape[-1] // chunks[-1])
        for i in range(n):
            part = values[..., i * chunks[-1] : (i + 1) * chunks[-1]]
            pad = chunks[-1] - part.shape[-1]
            if pad:  # stored chunks are full size
                part = np.concatenate([part, np.zeros((*part.shape[:-1], pad), dtype)], axis=-1)
            index = ".".join(["0"] * (values.ndim - 1) + [str(i)])
            objects[f"{name}/{path}/{index}"] = codec.encode(np.ascontiguousarray(part))
        return {f"{path}/.zarray": meta, f"{path}/.zattrs": attrs}

    metadata = {
        **array("Qout", q, (len(MEMBERS), len(OFFSETS), step), "<f4",
                {"_ARRAY_DIMENSIONS": list(dims), "units": units}),
        **array("rivid", RIVIDS, (2,), "<i4", {"_ARRAY_DIMENSIONS": ["rivid"]}),
        **array("time", OFFSETS, (len(OFFSETS),), "<i4",
                {"_ARRAY_DIMENSIONS": ["time"], "units": "seconds since 2026-12-22"}),
        **array("ensemble", MEMBERS, (len(MEMBERS),), "<i8", {"_ARRAY_DIMENSIONS": ["ensemble"]}),
    }  # fmt: skip
    objects[f"{name}/.zmetadata"] = json.dumps(
        {"metadata": metadata, "zarr_consolidated_format": 1}
    ).encode()


@pytest.fixture
def bucket(monkeypatch):
    """A fake bucket: object key -> bytes; the top level listed from the keys."""
    objects: dict[str, bytes] = {}

    def get(url):
        key = url.removeprefix(f"{geoglows.URL}/")
        if key not in objects:
            raise urllib.error.HTTPError(url, 404, "Not Found", None, None)  # type: ignore[arg-type]
        return objects[key]

    def top():
        return sorted({k.split("/")[0] + "/" for k in objects if "/" in k})

    monkeypatch.setattr(geoglows, "_get", get)
    monkeypatch.setattr(geoglows, "_list_top", top)
    return objects


def test_parse_names():
    f = geoglows.parse("2026122200.zarr/")
    assert f is not None and f.name == NAME and f.reference_time == DAY
    assert geoglows.parse("index.html") is None
    assert geoglows.parse("2026122200.zarr/Qout/0.0.0") is None


def test_forecasts_list_the_window(bucket):
    for day in (21, 22, 23):
        bucket[f"202612{day}00.zarr/.zmetadata"] = b"{}"
    bucket["index.html"] = b""
    got = geoglows.forecasts(DAY, DAY + timedelta(days=1))
    assert [f.name for f in got] == ["2026122200.zarr", "2026122300.zarr"]


def test_rows_are_the_members_values_at_the_rivers(bucket, caplog):
    zarr(bucket)
    found = geoglows.forecasts(DAY, DAY)
    with caplog.at_level(logging.WARNING):
        rows = pa.concat_tables(
            geoglows.read_points(found, ["710000001", 710000004, "710000005", 999])
        )
    assert "1 of 4 rivers not in the forecast" in caplog.text
    got = sorted((r["series_key"], r["value_time"], r["value"]) for r in rows.to_pylist())
    # member 52: its last time is NaN, and 710000005 (position 2) has no values at all
    assert got == [
        ("710000001", DAY, 52010.0), ("710000001", DAY + timedelta(hours=1), 52011.0),
        ("710000004", DAY, 52040.0), ("710000004", DAY + timedelta(hours=1), 52041.0),
    ]  # fmt: skip
    assert set(rows["reference_time"].to_pylist()) == {DAY}
    assert rows.schema.field("value_time").type == pa.timestamp("us", "UTC")


def test_another_member_and_every_chunk(bucket):
    zarr(bucket)
    rows = pa.concat_tables(
        geoglows.read_points(geoglows.forecasts(DAY, DAY), RIVIDS, member=1, batch_chunks=1)
    )
    assert rows.num_rows == len(RIVIDS) * len(OFFSETS)
    by_river = {r["series_key"]: r["value"] for r in rows.to_pylist() if r["value_time"] == DAY}
    assert by_river == {str(rid): 1000.0 + i * 10 for i, rid in enumerate(RIVIDS)}


def test_a_forecast_gone_is_skipped(bucket):
    zarr(bucket)
    gone = geoglows.Forecast("2026122100.zarr", DAY - timedelta(days=1))
    rows = list(geoglows.read_points([gone, *geoglows.forecasts(DAY, DAY)], [710000001]))
    assert sum(t.num_rows for t in rows) == 2


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"dims": ("time", "ensemble", "rivid")}, "unexpected Qout dimensions"),
        ({"units": "ft3 s-1"}, "unexpected Qout units"),
    ],
)
def test_an_unexpected_forecast_is_refused(bucket, kwargs, message):
    zarr(bucket, **kwargs)
    with pytest.raises(ValueError, match=message):
        list(geoglows.read_points(geoglows.forecasts(DAY, DAY), [710000001]))


def test_a_missing_member_is_refused(bucket):
    zarr(bucket)
    with pytest.raises(ValueError, match="no member 7"):
        list(geoglows.read_points(geoglows.forecasts(DAY, DAY), [710000001], member=7))


def test_members_split_across_chunks_are_refused(bucket):
    zarr(bucket)
    meta = json.loads(bucket[f"{NAME}/.zmetadata"])
    meta["metadata"]["Qout/.zarray"]["chunks"] = [2, len(OFFSETS), 2]
    bucket[f"{NAME}/.zmetadata"] = json.dumps(meta).encode()
    with pytest.raises(ValueError, match="span chunks"):
        list(geoglows.read_points(geoglows.forecasts(DAY, DAY), [710000001]))


@pytest.mark.skipif(not os.environ.get("TEEHR_LIVE_GEOGLOWS"), reason="set TEEHR_LIVE_GEOGLOWS=1")
def test_live_high_res():
    day = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)
    found = geoglows.forecasts(day, day)
    assert [f.reference_time for f in found] == [day]
    rows = pa.concat_tables(geoglows.read_points(found, [710045661]))
    assert rows.num_rows == 240  # hourly, 10 days
    assert min(rows["value_time"].to_pylist()) == day
