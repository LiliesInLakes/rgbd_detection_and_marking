#!/usr/bin/env python3
"""Vectorised occupancy-grid helpers in the map frame.

Conversions honour the grid origin INCLUDING its yaw, so they work with
maps/costmaps whose origin.orientation is a rotation (SLAM tiles, sliced
windows), not just axis-aligned ones.
"""

import math

import numpy as np


def array_from_grid(msg):
    """OccupancyGrid -> int16 (H, W) array (row 0 = top row). -1 unknown kept."""
    return np.asarray(msg.data, dtype=np.int16).reshape(msg.info.height, msg.info.width)


def cell_to_world_arr(info, rows, cols):
    """Grid (rows, cols) -> map-frame (x, y) cell centres, honouring origin yaw."""
    res = info.resolution
    lx = (np.asarray(cols, dtype=float) + 0.5) * res
    ly = (np.asarray(rows, dtype=float) + 0.5) * res
    q = info.origin.orientation
    yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    cy, sy = math.cos(yaw), math.sin(yaw)
    x = info.origin.position.x + lx * cy - ly * sy
    y = info.origin.position.y + lx * sy + ly * cy
    return x, y


def world_to_cell_arr(info, x, y):
    """Map-frame (x, y) -> grid (rows, cols), honouring origin yaw. Bottom-left origin."""
    res = info.resolution
    q = info.origin.orientation
    yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    cy, sy = math.cos(yaw), math.sin(yaw)
    dx = np.asarray(x, dtype=float) - info.origin.position.x
    dy = np.asarray(y, dtype=float) - info.origin.position.y
    # rotate world offset into grid axes
    gx = dx * cy + dy * sy
    gy = -dx * sy + dy * cy
    cols = np.floor(gx / res).astype(int)
    rows = np.floor(gy / res).astype(int)
    return rows, cols


def nearest_traversable_cell(trav, r0, c0, max_r):
    """Nearest (row, col) with trav True within Chebyshev radius max_r of (r0, c0).

    If (r0, c0) itself is traversable, returns it. Otherwise expands ring by ring
    (Chebyshev shells) so distant goals never scan the whole map, and returns the
    EUCLIDEAN-nearest traversable cell on the first shell that has one. Scanning
    the shell perimeter only, rather than the whole bounding box in raster order,
    matters because both planners snap start and goal through this: a raster scan
    returns the top-left corner of the box, which can sit on the far side of the
    drone from the true nearest free cell.
    """
    h, w = trav.shape
    if 0 <= r0 < h and 0 <= c0 < w and trav[r0, c0]:
        return int(r0), int(c0)

    for rad in range(1, max_r + 1):
        rows, cols = _ring(r0, c0, rad, h, w)
        if rows.size == 0:
            continue
        hit = trav[rows, cols]
        if not hit.any():
            continue
        rows, cols = rows[hit], cols[hit]
        d = (rows - r0) ** 2 + (cols - c0) ** 2
        i = int(np.argmin(d))
        return int(rows[i]), int(cols[i])
    return None


def _ring(r0, c0, rad, h, w):
    """In-bounds cells at Chebyshev distance exactly `rad` from (r0, c0)."""
    span = np.arange(r0 - rad, r0 + rad + 1)
    top = np.full(span.shape, r0 - rad)
    bot = np.full(span.shape, r0 + rad)
    # top and bottom edges span the full width; left/right edges skip the corners
    inner = np.arange(r0 - rad + 1, r0 + rad)
    rows = np.concatenate([top, bot, inner, inner])
    cols = np.concatenate([span, span,
                           np.full(inner.shape, c0 - rad),
                           np.full(inner.shape, c0 + rad)])
    ok = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    return rows[ok], cols[ok]
