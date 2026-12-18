"""Geometry hashes: one string per geometry that changes only when its shape does.

A layer stores each polygon's hash in ``geometry_hash`` and a weights dataset the hash its
weights were built from, so comparing a layer revision is a join on key and hash. Every
writer hashes the same way, here (layer writers through
:func:`teehr_core.warehouse.prepare_layer`). Needs shapely (the ``geometry`` extra).
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pyarrow as pa

__all__ = ["GEOMETRY_HASH_METHOD", "PRECISION", "geometry_hash"]

#: The recipe's version, kept in layers' and weights datasets' table properties
#: (``teehr.geometry_hash_method``).
#: A new version changes every hash, so revisions across it compare as all changed.
GEOMETRY_HASH_METHOD = "1"

#: Coordinates are snapped to this grid (degrees, about 1 cm) before hashing, so float noise
#: from reprojection or re-saving isn't a change.
PRECISION = 1e-7


def geometry_hash(geometries: Any) -> pa.StringArray:
    """Return each geometry's hash: 32 hex characters, null where the geometry is null.

    ``geometries``: shapely geometries (an array or a list). Snapped to :data:`PRECISION`,
    normalized (vertex order, ring orientation and part order), written as 2D little-endian
    WKB without an SRID, and hashed with BLAKE2b (16 bytes).
    """
    import shapely

    geoms = np.asarray(geometries, dtype=object)
    snapped = shapely.normalize(shapely.set_precision(geoms, PRECISION))
    wkb = shapely.to_wkb(snapped, byte_order=1, output_dimension=2, include_srid=False)
    return pa.array(
        [None if b is None else hashlib.blake2b(b, digest_size=16).hexdigest() for b in wkb],
        pa.string(),
    )
