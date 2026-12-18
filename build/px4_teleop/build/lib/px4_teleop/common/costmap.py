#!/usr/bin/env python3
"""The costmap cost model, shared by global_costmap and local_costmap.

Single source of truth for the 0..100 convention both planners read:

    100  obstacle
     99  inscribed plateau -- within inscribed_radius of an obstacle, so the
         drone's footprint would overlap it
   1..98 inflation gradient
      0  free and maximally clear
     -1  unknown

The two maps used to disagree. `local_costmap` marked everything within
`robot_radius` as 100 (no 99 plateau), ramped linearly to 0, and had no
representation for unknown, so "traversable" and "how risky is this cell"
meant different things depending on which map a planner was looking at.
They now differ only in their PARAMETERS, which is what makes a loose global
layer and a strict local layer reasonable to compare.

`inscribed_radius` is the one parameter that must NOT differ: it is the
measured swept radius (0.39 m), it defines the traversable set, and a local
map with a smaller one could route somewhere the global layer considers
unsafe.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt

LETHAL = 100
INSCRIBED = 99
UNKNOWN = -1
MAX_GRADIENT = 98.0


def shape_cost(d, inscribed_radius, inflation_radius, cost_scaling_factor,
               clearance_weight=0.0, clearance_power=1.0, clearance_max=3.0):
    """Cost for free cells outside the inscribed plateau, from their distance `d`.

    Two terms, summed:
      * the Nav2 exponential, which gives fine resolution right next to a wall
        but is deliberately truncated at inflation_radius;
      * a clearance term normalised against a FIXED maximum clearance, which
        never saturates, so open space keeps a gradient toward its centre.

    Summed rather than combined with max(), because max() lets whichever term
    is larger erase the other's gradient -- in a corridor the clearance term is
    uniformly high and would flatten exactly the region the Nav2 term resolves
    well.

    `clearance_max` is FIXED on purpose and must not be replaced by the
    observed or windowed maximum. Scaling against what has been seen reshapes
    every corridor's cost the moment exploration opens somewhere wider, so a
    route preferred one second is not the next; a WINDOWED maximum is worse
    still, because it bleeds a nearby room's width back into the corridor (a
    cell 2 m from a doorway scored 76 instead of 1), biasing the planner away
    from short routes that pass near open space. Both were measured and
    rejected.

    `clearance_weight = 0` reproduces the plain Nav2 field exactly.
    """
    shaped = np.where(d < inflation_radius,
                      MAX_GRADIENT * np.exp(-cost_scaling_factor *
                                            (d - inscribed_radius)),
                      0.0)
    if clearance_weight > 0.0:
        span = max(1e-6, clearance_max - inscribed_radius)
        u = np.clip((d - inscribed_radius) / span, 0.0, 1.0)
        shaped = shaped + clearance_weight * (1.0 - u) ** clearance_power

    # Anything with a non-zero contribution floors at 1; a cell with no
    # contribution at all stays 0, which is what keeps clearance_weight = 0
    # identical to the pre-clearance behaviour.
    out = np.clip(shaped, 0.0, MAX_GRADIENT)
    return np.where(out > 0.0, np.maximum(out, 1.0), 0.0).astype(np.int8)


def build_cost(occ, unk, res, inscribed_radius, inflation_radius,
               cost_scaling_factor, clearance_weight=0.0, clearance_power=1.0,
               clearance_max=3.0, unknown_as_obstacle=False):
    """Full cost grid from boolean occupied / unknown masks.

    `unknown_as_obstacle` only decides whether unknown cells SEED inflation.
    Unknown stays -1 and untraversable either way. With it true, every
    known-free cell within inscribed_radius of unknown got the 99 plateau, so a
    frontier -- unknown-adjacent by definition -- was unreachable by
    construction. Default false.
    """
    h, w = occ.shape
    cost = np.zeros((h, w), dtype=np.int8)
    cost[occ] = LETHAL
    if unk is not None and unk.any():
        cost[unk] = UNKNOWN
    else:
        unk = np.zeros_like(occ)

    blocked = occ | unk if unknown_as_obstacle else occ
    if blocked.any():
        dist = distance_transform_edt(~blocked) * res
    else:
        dist = np.full((h, w), inflation_radius + 1.0)

    free = ~occ & ~unk
    plateau = free & (dist > 0) & (dist <= inscribed_radius)
    beyond = free & (dist > inscribed_radius)
    cost[plateau] = INSCRIBED
    if beyond.any():
        cost[beyond] = shape_cost(dist[beyond], inscribed_radius,
                                  inflation_radius, cost_scaling_factor,
                                  clearance_weight, clearance_power,
                                  clearance_max)
    return cost
