"""GEOGLOWS v2 River Forecast System streamflow forecasts at rivers, from its public S3 bucket.

GEOGLOWS (ECMWF runoff routed by RAPID over the v2 river network) publishes one forecast a day,
at 00 UTC, as a zarr (v2, consolidated metadata) named for its cycle: ``YYYYMMDDHH.zarr`` in
``s3://geoglows-v2-forecasts`` (us-west-2, anonymous). Its ``Qout`` is discharge in m3/s
(:data:`UNIT`) over ``(ensemble, time, rivid)``: members 1-51 are 3-hourly to 15 days, member
52 (:data:`HIGH_RES`) is hourly to 10 days, and each is NaN where it has no value. A chunk holds
every member and time of a run of rivers (686 of them), so reading one member at a river reads
the whole chunk.

Rows are ``series_key`` (the river id, e.g. ``710045661``), ``reference_time`` (the cycle),
``value_time`` (the cycle plus the ``time`` coordinate) and ``value``, for one member, with no
``member`` column. Values missing (NaN) are dropped; a forecast that is gone (404) is skipped
with a warning. Shapes, chunks, codecs and time units come from each forecast's metadata.

    from teehr_core.fetch import geoglows

    found = geoglows.forecasts(start, end)
    for batch in geoglows.read_points(found, ["710045661", "710053735"]):
        ...
"""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numcodecs
import numpy as np
import pyarrow as pa

logger = logging.getLogger(__name__)

BUCKET = "geoglows-v2-forecasts"
#: The dual-stack endpoint, so a host with IPv6 egress reads over it (in AWS, skipping a
#: NAT gateway's per-GB charge); the bucket is in us-west-2.
URL = f"https://{BUCKET}.s3.dualstack.us-west-2.amazonaws.com"
#: The unit of ``value``.
UNIT = "m3/s"
#: The high-resolution member: hourly, to 10 days.
HIGH_RES = 52
TRIES = 4
_S3 = "{http://s3.amazonaws.com/doc/2006-03-01/}"
_NAME = re.compile(r"^(?P<cycle>\d{10})\.zarr/?$")
_SECONDS_SINCE = re.compile(r"^seconds since (?P<origin>\d{4}-\d{2}-\d{2}(?:[ T][\d:]+)?)$")


@dataclass(frozen=True)
class Forecast:
    """One day's forecast: its zarr's name in the bucket, and its cycle."""

    name: str
    reference_time: datetime


def parse(prefix: str) -> Forecast | None:
    """Return a forecast from its zarr's name in the bucket (None for anything else).

    Examples
    --------
    >>> parse("2026122200.zarr/").reference_time.isoformat()
    '2026-12-22T00:00:00+00:00'
    >>> parse("index.html") is None
    True
    """
    match = _NAME.match(prefix)
    if match is None:
        return None
    cycle = datetime.strptime(match["cycle"], "%Y%m%d%H").replace(tzinfo=UTC)
    return Forecast(name=prefix.rstrip("/"), reference_time=cycle)


def _get(url: str) -> bytes:
    """GET a public URL, retrying transient failures (a missing object is not one)."""
    for attempt in range(TRIES):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                body: bytes = resp.read()
                return body
        except urllib.error.HTTPError as exc:
            if exc.code == 404 or attempt == TRIES - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == TRIES - 1:
                raise
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def _list_top() -> list[str]:
    """List the bucket's top-level "directories" (S3 ListObjectsV2, anonymous, by ``/``)."""
    names: list[str] = []
    token = None
    while True:
        query = {"list-type": "2", "delimiter": "/"}
        if token:
            query["continuation-token"] = token
        page = ET.fromstring(_get(f"{URL}/?{urllib.parse.urlencode(query)}"))
        names.extend(e.findtext(f"{_S3}Prefix") or "" for e in page.iter(f"{_S3}CommonPrefixes"))
        token = page.findtext(f"{_S3}NextContinuationToken")
        if not token:
            return names


def forecasts(start: datetime, end: datetime) -> list[Forecast]:
    """List the forecasts whose cycles are from ``start`` to ``end`` (both included).

    Parameters
    ----------
    start, end : datetime
        The cycles' window (UTC).

    Returns
    -------
    list[Forecast]
        Sorted by cycle.

    Examples
    --------
    >>> found = forecasts(datetime(2026, 12, 20, tzinfo=UTC), datetime(2026, 12, 22, tzinfo=UTC))
    >>> [f.name for f in found]
    ['2026122000.zarr', '2026122100.zarr', '2026122200.zarr']
    """
    found = (parse(name) for name in _list_top())
    return sorted(
        (f for f in found if f is not None and start <= f.reference_time <= end),
        key=lambda f: f.reference_time,
    )


@dataclass(frozen=True)
class _Array:
    """A zarr v2 array's layout, from its ``.zarray``."""

    path: str
    shape: tuple[int, ...]
    chunks: tuple[int, ...]
    dtype: np.dtype[Any]
    codec: Any
    separator: str

    @classmethod
    def of(cls, path: str, meta: dict[str, Any]) -> _Array:
        if meta.get("filters"):
            raise ValueError(f"{path}: zarr filters aren't supported ({meta['filters']})")
        if meta.get("order", "C") != "C":
            raise ValueError(f"{path}: only C order is supported")
        codec = numcodecs.get_codec(meta["compressor"]) if meta.get("compressor") else None
        return cls(path, tuple(meta["shape"]), tuple(meta["chunks"]), np.dtype(meta["dtype"]),
                   codec, meta.get("dimension_separator", "."))  # fmt: skip

    def key(self, index: tuple[int, ...]) -> str:
        return f"{self.path}/{self.separator.join(str(i) for i in index)}"

    def decode(self, body: bytes) -> np.ndarray:
        """One chunk's values (stored chunks are full size, edge ones padded)."""
        raw = self.codec.decode(body) if self.codec else body
        return np.frombuffer(raw, dtype=self.dtype).reshape(self.chunks)


@dataclass(frozen=True)
class Opened:
    """What reading a forecast's rivers needs: ``Qout``'s layout and its coordinates."""

    forecast: Forecast
    qout: _Array
    rivids: np.ndarray
    value_times: np.ndarray  # datetime64[us], UTC
    members: np.ndarray


def _times(units: str, offsets: np.ndarray) -> np.ndarray:
    """Convert ``time``'s values (CF ``seconds since ...``) to UTC datetime64[us].

    Examples
    --------
    >>> _times("seconds since 2026-12-22", np.array([0, 3600]))
    array(['2026-12-22T00:00:00.000000', '2026-12-22T01:00:00.000000'],
          dtype='datetime64[us]')
    """
    match = _SECONDS_SINCE.match(units.strip())
    if match is None:
        raise ValueError(f"unexpected time units {units!r}: expected 'seconds since <date>'")
    origin = np.datetime64(match["origin"].replace(" ", "T"), "us")
    return origin + offsets.astype("int64") * np.timedelta64(1_000_000, "us")


def _whole(array: _Array, url: str) -> np.ndarray:
    """Read a whole 1-D coordinate array."""
    (length,), (step,) = array.shape, array.chunks
    parts = [array.decode(_get(f"{url}/{array.key((i,))}")) for i in range(-(-length // step))]
    return np.concatenate(parts)[:length]


def open_forecast(forecast: Forecast) -> Opened:
    """Read a forecast's metadata and coordinates (rivers, times, members), not its values."""
    url = f"{URL}/{forecast.name}"
    meta = json.loads(_get(f"{url}/.zmetadata"))["metadata"]
    dims = meta["Qout/.zattrs"]["_ARRAY_DIMENSIONS"]
    if dims != ["ensemble", "time", "rivid"]:
        raise ValueError(f"{forecast.name}: unexpected Qout dimensions {dims}")
    units = meta["Qout/.zattrs"].get("units")
    if units != "m3 s-1":
        raise ValueError(f"{forecast.name}: unexpected Qout units {units!r}")
    qout = _Array.of("Qout", meta["Qout/.zarray"])
    if any(c < n for c, n in zip(qout.chunks[:2], qout.shape[:2], strict=True)):
        raise ValueError(f"{forecast.name}: Qout's members and times span chunks {qout.chunks}")
    coords = {
        n: _whole(_Array.of(n, meta[f"{n}/.zarray"]), url) for n in ("rivid", "time", "ensemble")
    }
    return Opened(
        forecast=forecast,
        qout=qout,
        rivids=coords["rivid"],
        value_times=_times(meta["time/.zattrs"]["units"], coords["time"]),
        members=coords["ensemble"],
    )


def chunk_rows(
    opened: Opened, body: bytes, member_index: int, positions: np.ndarray, keys: list[str]
) -> pa.Table | None:
    """Return one ``Qout`` chunk's rows (its bytes) for one member at some of its rivers.

    Parameters
    ----------
    opened : Opened
        From :func:`open_forecast`.
    body : bytes
        The chunk, as stored.
    member_index : int
        The member's index along ``ensemble``.
    positions : np.ndarray
        The rivers' positions within the chunk (along ``rivid``).
    keys : list[str]
        Their series keys, in the same order.

    Returns
    -------
    pa.Table or None
        ``series_key``, ``reference_time``, ``value_time``, ``value``; None if all are NaN.
    """
    # (time, river): the member first, so the rivers' axis stays last
    values = opened.qout.decode(body)[member_index][: len(opened.value_times)][:, positions]
    flat = values.T.astype(np.float64).ravel()  # river by river, each in time order
    keep = ~np.isnan(flat)
    if not keep.any():
        return None
    n_times = values.shape[0]
    series = np.repeat(np.array(keys, dtype=object), n_times)[keep]
    times = np.tile(opened.value_times, len(keys))[keep]
    n = int(keep.sum())
    return pa.table({
        "series_key": pa.array(series, pa.string()),
        "reference_time": pa.array([opened.forecast.reference_time] * n, pa.timestamp("us", "UTC")),
        "value_time": pa.array(times, pa.timestamp("us")).cast(pa.timestamp("us", "UTC")),
        "value": pa.array(flat[keep], pa.float64()),
    })  # fmt: skip


def _plan(opened: Opened, rivers: np.ndarray) -> dict[int, tuple[np.ndarray, list[str]]]:
    """Find the chunks along ``rivid`` holding ``rivers``: chunk -> (positions in it, keys)."""
    order = np.argsort(opened.rivids, kind="stable")
    found = np.searchsorted(opened.rivids, rivers, sorter=order)
    found = np.clip(found, 0, len(order) - 1)
    hit = opened.rivids[order[found]] == rivers
    missing = len(rivers) - int(hit.sum())
    if missing:
        logger.warning("%s: %d of %d rivers not in the forecast", opened.forecast.name, missing,
                       len(rivers))  # fmt: skip
    index = order[found[hit]]
    step = opened.qout.chunks[2]
    plan: dict[int, tuple[np.ndarray, list[str]]] = {}
    for chunk in np.unique(index // step):
        mine = index[index // step == chunk]
        plan[int(chunk)] = (mine - chunk * step, [str(r) for r in opened.rivids[mine]])
    return plan


def read_points(
    found: Iterable[Forecast],
    rivers: Iterable[str | int],
    member: int = HIGH_RES,
    workers: int = 16,
    batch_chunks: int = 64,
) -> Iterator[pa.Table]:
    """Read one member's values at the rivers from the forecasts, ``batch_chunks`` chunks a table.

    Parameters
    ----------
    found : Iterable[Forecast]
        From :func:`forecasts`.
    rivers : Iterable[str or int]
        River ids (``710045661``, or 710045661), as series keys are.
    member : int, default :data:`HIGH_RES`
        The ensemble member (1-52).
    workers : int, default 16
        Chunks fetched at once (each about 15 MB stored, 40 MB decoded).
    batch_chunks : int, default 64
        Chunks per table.

    Yields
    ------
    pa.Table
        ``series_key``, ``reference_time``, ``value_time``, ``value``: a forecast's rivers in
        chunk order, each in time order.

    Examples
    --------
    >>> for batch in read_points(forecasts(start, end), ["710045661"]):
    ...     print(batch.num_rows)
    """
    ids = np.unique(np.array([int(r) for r in rivers], dtype=np.int64))
    if not len(ids):
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for forecast in found:
            try:
                opened = open_forecast(forecast)
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    raise
                logger.warning("%s: gone (404), skipped", forecast.name)
                continue
            (where,) = np.nonzero(opened.members == member)
            if not len(where):
                raise ValueError(f"{forecast.name}: no member {member} in {opened.members}")
            plan = sorted(_plan(opened, ids).items())
            url = f"{URL}/{forecast.name}"

            def read(
                item: tuple[int, tuple[np.ndarray, list[str]]],
                opened: Opened = opened,
                url: str = url,
                m: int = int(where[0]),
            ) -> pa.Table | None:
                chunk, (positions, keys) = item
                body = _get(f"{url}/{opened.qout.key((0, 0, chunk))}")
                return chunk_rows(opened, body, m, positions, keys)

            for begin in range(0, len(plan), batch_chunks):
                chunks = plan[begin : begin + batch_chunks]
                tables = [t for t in pool.map(read, chunks) if t is not None]
                if tables:
                    yield pa.concat_tables(tables)
