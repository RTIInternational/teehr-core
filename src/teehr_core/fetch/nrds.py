"""NextGen Research DataStream (NRDS) streamflow forecasts at reaches, from its public S3 bucket.

The DataStream runs NextGen models over the v2.2 hydrofabric on NWM forcing and writes
t-route's output per cycle and VPU (``troute_output_<YYYYMMDDHHMM>.parquet``) under
``outputs/<model>/v2.2_hydrofabric/ngen.YYYYMMDD/<configuration>/HH/[<member>/]VPU_xx/``.
Rows are ``series_key`` (``nrds22-<feature_id>``), ``reference_time`` (the cycle: the day
and ``HH`` in the path), ``value_time`` (the file's ``time``, UTC) and ``value`` (its
``flow``) in m3/s (:data:`UNIT`).

As the legacy ingest did:

- short range (hourly cycles, 18 hours) and medium range member 1 (6-hourly cycles, ten daily
  files of 24 hours) are read, with no ``member``;
- each value keeps the file's ``time``: t-route's times are an hour after the model's
  (a cycle's first is two hours after it), and legacy kept them as they are.

Unlike legacy, a cycle's files are listed rather than named, so cycle 23 (whose first file is
the next day's) isn't missed; a file that is gone (404) is skipped with a warning; values
missing (null or NaN) are dropped.

    from teehr_core.fetch import nrds

    found = nrds.files("cfe_nom", "short_range", start, end)
    for batch in nrds.read_points(found, ["nrds22-1234", "nrds22-5678"]):
        ...
"""

from __future__ import annotations

import io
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
from datetime import UTC, datetime, timedelta

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

BUCKET = "ciroh-community-ngen-datastream"
URL = f"https://{BUCKET}.s3.amazonaws.com"
#: The hydrofabric the runs are on, and the series keys' prefix (legacy's location ids).
HYDROFABRIC = "v2.2_hydrofabric"
PREFIX = "nrds22"
#: The unit of ``value``.
UNIT = "m3/s"
#: The models legacy ingested (their directories in the bucket).
MODELS = ("cfe_nom", "lstm_0")
#: The configurations legacy ingested, and the member read of each (None: not an ensemble).
CONFIGURATIONS = {"short_range": None, "medium_range": "1"}
TRIES = 4
_S3 = "{http://s3.amazonaws.com/doc/2006-03-01/}"

_NAME = re.compile(
    r"ngen\.(?P<day>\d{8})/(?P<configuration>[a-z_]+)/(?P<hour>\d{2})/(?:(?P<member>\d+)/)?"
    r"(?P<vpu>VPU_\w+)/ngen-run/outputs/troute/troute_output_\d{12}\.parquet$"
)


@dataclass(frozen=True)
class File:
    """One t-route output file: its object key, cycle, member and VPU."""

    key: str
    reference_time: datetime
    member: str | None
    vpu: str


def parse(key: str) -> File | None:
    """Return a t-route output file's cycle from its object key (None for other objects).

    Examples
    --------
    >>> f = parse("outputs/cfe_nom/v2.2_hydrofabric/ngen.20261127/short_range/23/VPU_01/"
    ...           "ngen-run/outputs/troute/troute_output_202611280000.parquet")
    >>> f.reference_time.isoformat(), f.member, f.vpu
    ('2026-11-27T23:00:00+00:00', None, 'VPU_01')
    """
    match = _NAME.search(key)
    if match is None:
        return None
    cycle = datetime.strptime(match["day"], "%Y%m%d").replace(tzinfo=UTC) + timedelta(
        hours=int(match["hour"])
    )
    return File(key=key, reference_time=cycle, member=match["member"], vpu=match["vpu"])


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


def _list(prefix: str) -> list[str]:
    """Every object key under ``prefix`` in the bucket (S3 ListObjectsV2, anonymous)."""
    keys: list[str] = []
    token = None
    while True:
        query = {"list-type": "2", "prefix": prefix}
        if token:
            query["continuation-token"] = token
        page = ET.fromstring(_get(f"{URL}/?{urllib.parse.urlencode(query)}"))
        keys.extend(e.text or "" for e in page.iter(f"{_S3}Key"))
        token = page.findtext(f"{_S3}NextContinuationToken")
        if not token:
            return keys


def files(model: str, configuration: str, start: datetime, end: datetime) -> list[File]:
    """List the t-route output files of the cycles from ``start`` to ``end`` (both included).

    Parameters
    ----------
    model : str
        Its directory in the bucket, one of :data:`MODELS` (others are listed the same way).
    configuration : str
        One of :data:`CONFIGURATIONS`; medium range is its member's files only.
    start, end : datetime
        The cycles' window (UTC).

    Returns
    -------
    list[File]
        Sorted by cycle, then key.

    Examples
    --------
    >>> found = files("lstm_0", "medium_range", datetime(2026, 11, 27, tzinfo=UTC),
    ...               datetime(2026, 11, 27, 23, tzinfo=UTC))
    >>> len({f.reference_time for f in found})
    4
    """
    if configuration not in CONFIGURATIONS:
        raise ValueError(f"unknown configuration {configuration!r}: one of {list(CONFIGURATIONS)}")
    member = CONFIGURATIONS[configuration]
    found: list[File] = []
    day = start.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    while day <= end:
        prefix = f"outputs/{model}/{HYDROFABRIC}/ngen.{day:%Y%m%d}/{configuration}/"
        for key in _list(prefix):
            f = parse(key)
            if f is None or f.member != member or not start <= f.reference_time <= end:
                continue
            found.append(f)
        day += timedelta(days=1)
    return sorted(found, key=lambda f: (f.reference_time, f.key))


def reach_id(key: str | int) -> int:
    """``nrds22-1234``, ``1234`` or 1234 -> 1234."""
    return int(str(key).rsplit("-", 1)[-1])


def _read(f: File, wanted: pa.Array) -> pa.Table | None:
    """One file's rows for the ``wanted`` feature ids; None if it has none or is gone."""
    try:
        body = _get(f"{URL}/{urllib.parse.quote(f.key)}")
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
        logger.warning("%s: gone (404), skipped", f.key)
        return None
    return rows(f, body, wanted)


def rows(f: File, body: bytes, wanted: pa.Array) -> pa.Table | None:
    """Return a t-route output file's rows (its bytes) for the ``wanted`` feature ids, or None.

    Examples
    --------
    >>> rows(f, body, pa.array([1234, 5678])).column_names
    ['series_key', 'reference_time', 'value_time', 'value']
    """
    table = pq.read_table(io.BytesIO(body), columns=["feature_id", "time", "flow"])
    table = table.filter(pc.is_in(table["feature_id"], wanted))
    flow = table["flow"].cast(pa.float64())
    table = table.filter(pc.and_(pc.is_valid(flow), pc.invert(pc.is_nan(flow))))
    if not table.num_rows:
        return None
    n = table.num_rows
    keys = pc.binary_join_element_wise(f"{PREFIX}-", table["feature_id"].cast(pa.string()), "")
    return pa.table({
        "series_key": keys,
        "reference_time": pa.array([f.reference_time] * n, pa.timestamp("us", "UTC")),
        "value_time": table["time"].cast(pa.timestamp("us")).cast(pa.timestamp("us", "UTC")),
        "value": table["flow"].cast(pa.float64()),
    })  # fmt: skip


def read_points(
    found: Iterable[File],
    reaches: Iterable[str | int],
    workers: int = 16,
    batch_files: int = 100,
) -> Iterator[pa.Table]:
    """Read the reaches' values from the files, ``batch_files`` files per table.

    Parameters
    ----------
    found : Iterable[File]
        From :func:`files`.
    reaches : Iterable[str or int]
        Feature ids (``1234``) or series keys (``nrds22-1234``).
    workers : int, default 16
        Files fetched at once.
    batch_files : int, default 100
        Files per table; a batch's files are held until the batch is done.

    Yields
    ------
    pa.Table
        ``series_key``, ``reference_time``, ``value_time``, ``value``, in the files' order.

    Examples
    --------
    >>> for batch in read_points(found, ["nrds22-1234"]):
    ...     print(batch.num_rows)
    """
    ids = pa.array(np.unique(np.array([reach_id(r) for r in reaches], dtype=np.int64)))
    ordered = list(found)
    if not len(ids) or not ordered:
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for begin in range(0, len(ordered), batch_files):
            chunk = ordered[begin : begin + batch_files]
            tables = [t for t in pool.map(lambda f: _read(f, ids), chunk) if t is not None]
            if tables:
                yield pa.concat_tables(tables)
