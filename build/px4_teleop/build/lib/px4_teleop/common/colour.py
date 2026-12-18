#!/usr/bin/env python3
"""Shared RViz colour helpers so frontier markers and path markers stay in sync."""

from std_msgs.msg import ColorRGBA


def hue_rgba_id(fid):
    """STABLE colour for a persistent frontier id (golden-angle hue).

    Colour does not depend on how many frontiers exist, so a frontier keeps its
    colour across map updates (an index-of-n spread would recolour every
    frontier whenever one appears or is explored away).
    """
    hue = (fid * 0.6180339887498949) % 1.0
    x = 1.0 - abs((hue * 6.0) % 2.0 - 1.0)
    r, g, b = [(1, x, 0), (x, 1, 0), (0, 1, x), (0, x, 1), (x, 0, 1), (1, 0, x)][int(hue * 6.0) % 6]
    return ColorRGBA(r=float(r), g=float(g), b=float(b), a=1.0)


# Named colours for the single-path planner overlays (path_colour param).
NAMED = {
    'white': ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0),
    'green': ColorRGBA(r=0.0, g=1.0, b=0.2, a=1.0),
    'red': ColorRGBA(r=1.0, g=0.1, b=0.0, a=1.0),
    'cyan': ColorRGBA(r=0.0, g=1.0, b=1.0, a=1.0),
    'yellow': ColorRGBA(r=1.0, g=1.0, b=0.0, a=1.0),
    'magenta': ColorRGBA(r=1.0, g=0.0, b=1.0, a=1.0),
}


def named_rgba(name, default='white'):
    """Look up a NAMED colour case-insensitively, falling back to `default`."""
    return NAMED.get(str(name).lower(), NAMED[default])
