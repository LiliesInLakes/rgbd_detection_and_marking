#!/usr/bin/env python3
"""Path post-processing shared by the planners.

Both planners turn a grid trace into a world-frame polyline and then hand the
same polyline to RViz (as a LINE_STRIP) and, for manhattan_planner, to
path_follower (as a nav_msgs/Path). path_follower walks that polyline vertex by
vertex to place its carrot, so a corner-only path would make it cut corners
between distant vertices; densify() is what keeps the vertex spacing bounded.
"""

import math

import numpy as np


def densify(pts, max_seg):
    """Insert points so no (N, 2) polyline segment exceeds max_seg; drop dups."""
    if max_seg is None or max_seg <= 0 or len(pts) < 2:
        return pts
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(1, int(math.ceil(math.hypot(*(b - a)) / max_seg)))
        for t in np.linspace(0.0, 1.0, n + 1)[1:]:
            p = a + (b - a) * t
            if math.hypot(*(p - out[-1])) > 1e-9:
                out.append(p)
    return np.asarray(out)
