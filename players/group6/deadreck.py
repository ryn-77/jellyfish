"""Large-memory strategy for Player 6 (8 bytes and up): dead reckoning.

Tiers by memory size, in order:
    8-15 bytes   position, headings, feeding and predator centres
    16-31 bytes  plus feeding entry point (chord-pair centre)
    32-63 bytes  plus predator entry point, strong anchor, heavy route pricing
    64+ bytes    plus Bayesian elimination grids for both zone centres

Dead-reckoning navigation (Group 6, Dec 6, 2026).

The idea, built from first principles after studying why Group 8 beats us
at 8-10 B: at 8+ bytes there is room to track our own position, and that is
worth more than a stored breeding vector.

- The breeding zone is the origin (0, 0). Every position is measured from
  it, so the breeding centre costs zero bits.
- We store our estimated position, updated each day by dead reckoning
  (add the velocity we just travelled). Newborns inherit the parent's
  memory, so their position starts at the parent's position.
- The feeding centre is stored relative to the breeding origin.
- Zone centres are refined from boundary crossings: when the jellyfish
  crosses a zone boundary, the boundary lies halfway along yesterday's
  step, which pins the centre. Every visit recalibrates.
- Routes are exact: for each pair of currents we solve for the days on
  each that reach the target (torus-wrapped), price the predator days on
  each leg analytically, and take the cheapest. If the direct route is
  risky we detour around the predator zone.

This module is our own implementation of that architecture. It is used
for memory sizes of 8 bytes and up, where the adaptive vector layout
runs out of room for a position. Sizes below 8 bytes keep adaptive.py.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from itertools import combinations
from math import cos, floor, hypot, pi, sin, sqrt

from core.constants import DAYS_PER_YEAR, OCEAN_SIZE, ZONE_RADIUS
from core.depth import Depth
from core.geometry import torus_delta, wrap
from core.seasons import Season
from core.snapshot import JellyfishSnapshot

# ---------------------------------------------------------------------------
# Memory layout
# ---------------------------------------------------------------------------
# Fields, most important first. A layout is chosen by the largest tier that
# fits in the memory size. Bits: pos 2xP, headings 4xH, feed 2xF, predator
# 2xPR + 1 known flag, feed_known 1, was_feed/was_breed/was_pred 3.


@dataclass(frozen=True)
class DRLayout:
    pos: int  # bits per position coordinate
    head: int  # bits per current heading
    feed: int  # bits per feeding-centre coordinate
    pred: int  # bits per predator-centre coordinate
    entry: int = 0  # bits per feeding-entry-point coordinate (0 = not stored)
    snake: int = 0  # reserved bits, kept for layout stability (unused)
    pred_entry: int = 0  # bits per predator-entry coordinate (32+ B)
    feed_grid: int = 0  # side of feeding-centre posterior grid (64+ B)
    pred_grid: int = 0  # side of predator-centre posterior grid (64+ B)

    @property
    def bits(self) -> int:
        total = (
            2 * self.pos
            + 4 * self.head
            + 2 * self.feed
            + 1  # feed_known
            + 3  # was_feed, was_breed, was_pred
            + 2 * self.pred
            + 1  # pred_known
        )
        if self.entry:
            total += 2 * self.entry + 1  # entry point + entry_known
        if self.snake:
            total += self.snake
        if self.pred_entry:
            total += 2 * self.pred_entry + 1
        total += self.feed_grid * self.feed_grid
        total += self.pred_grid * self.pred_grid
        return total


# (minimum bytes, layout), largest first.
_TIERS = (
    # 32+ B: same brain as 16 B plus a predator entry point, so the
    # predator centre gets the same chord-pair pin as the feeding centre.
    # Search-side memory (visited map, frontier, sector) was tested Dec 8
    # and did not confirm on fresh seeds, so it is not stored.
    (
        64,
        DRLayout(
            pos=13,
            head=7,
            feed=9,
            pred=8,
            entry=13,
            snake=6,
            pred_entry=13,
            feed_grid=16,
            pred_grid=8,
        ),
    ),
    (32, DRLayout(pos=13, head=7, feed=9, pred=8, entry=13, snake=6, pred_entry=13)),
    (16, DRLayout(pos=13, head=7, feed=9, pred=8, entry=13, snake=6)),
    (12, DRLayout(pos=11, head=6, feed=8, pred=7)),
    (10, DRLayout(pos=10, head=6, feed=7, pred=6)),
    (8, DRLayout(pos=8, head=5, feed=6, pred=4)),
)


def layout_for(memory_size: int) -> DRLayout:
    """The richest layout that fits, or the 8-byte one for larger sizes."""
    for minimum, layout in _TIERS:
        if memory_size >= minimum:
            return layout
    return _TIERS[-1][1]


@dataclass
class DRState:
    pos: tuple[float, float] = (0.0, 0.0)
    headings: tuple[float | None, ...] = (None, None, None, None)
    feed: tuple[float, float] = (0.0, 0.0)
    feed_known: bool = False
    pred: tuple[float, float] | None = None
    was_feed: bool = False
    was_breed: bool = False
    was_pred: bool = False
    entry: tuple[float, float] = (0.0, 0.0)  # feeding-zone entry boundary point
    entry_known: bool = False
    snake: int = 0  # reserved, unused
    pred_entry: tuple[float, float] = (0.0, 0.0)  # predator entry point
    pred_entry_known: bool = False
    feed_elim: int = 0  # eliminated feeding-centre cells (64+ B)
    pred_elim: int = 0  # eliminated predator-centre cells (64+ B)


class _Bits:
    def __init__(self, value: int = 0) -> None:
        self.value = value
        self.offset = 0

    def read(self, width: int) -> int:
        out = (self.value >> self.offset) & ((1 << width) - 1)
        self.offset += width
        return out

    def write(self, width: int, field: int) -> None:
        self.value |= (field & ((1 << width) - 1)) << self.offset
        self.offset += width


def _encode_coord(value: float, width: int, rng: random.Random) -> int:
    """Stochastic rounding so quantisation error does not drift one way."""
    scaled = (value % OCEAN_SIZE) / OCEAN_SIZE * (1 << width)
    nearest = round(scaled)
    if abs(scaled - nearest) < 1e-6:
        return nearest % (1 << width)
    return floor(scaled + rng.random()) % (1 << width)


def _decode_coord(raw: int, width: int) -> float:
    return raw * OCEAN_SIZE / (1 << width)


def _load(memory: bytearray, layout: DRLayout) -> DRState:
    size = (layout.bits + 7) // 8
    bits = _Bits(int.from_bytes(memory[:size], "little"))

    def point(width: int) -> tuple[float, float]:
        return _decode_coord(bits.read(width), width), _decode_coord(
            bits.read(width), width
        )

    state = DRState()
    state.pos = point(layout.pos)
    levels = (1 << layout.head) - 1
    headings = []
    for _ in range(4):
        raw = bits.read(layout.head)  # 0 means "not seen yet"
        headings.append(None if raw == 0 else (raw - 1) * 360.0 / levels)
    state.headings = tuple(headings)
    state.feed = point(layout.feed)
    state.feed_known = bool(bits.read(1))
    state.was_feed = bool(bits.read(1))
    state.was_breed = bool(bits.read(1))
    state.was_pred = bool(bits.read(1))
    if layout.pred:
        pred = point(layout.pred)
        if bits.read(1):
            state.pred = pred
    if layout.entry:
        state.entry = point(layout.entry)
        state.entry_known = bool(bits.read(1))
    if layout.snake:
        state.snake = bits.read(layout.snake)
    if layout.pred_entry:
        state.pred_entry = point(layout.pred_entry)
        state.pred_entry_known = bool(bits.read(1))
    if layout.feed_grid:
        state.feed_elim = bits.read(layout.feed_grid * layout.feed_grid)
    if layout.pred_grid:
        state.pred_elim = bits.read(layout.pred_grid * layout.pred_grid)
    return state


def _save(
    memory: bytearray, layout: DRLayout, state: DRState, rng: random.Random
) -> None:
    bits = _Bits()

    def point(p: tuple[float, float], width: int) -> None:
        bits.write(width, _encode_coord(p[0], width, rng))
        bits.write(width, _encode_coord(p[1], width, rng))

    point(state.pos, layout.pos)
    levels = (1 << layout.head) - 1
    for h in state.headings:
        raw = 0 if h is None else 1 + round(h / 360.0 * levels) % levels
        bits.write(layout.head, raw)
    point(state.feed, layout.feed)
    bits.write(1, state.feed_known)
    bits.write(1, state.was_feed)
    bits.write(1, state.was_breed)
    bits.write(1, state.was_pred)
    if layout.pred:
        point(state.pred or (0.0, 0.0), layout.pred)
        bits.write(1, state.pred is not None)
    if layout.entry:
        point(state.entry, layout.entry)
        bits.write(1, state.entry_known)
    if layout.snake:
        bits.write(layout.snake, state.snake)
    if layout.pred_entry:
        point(state.pred_entry, layout.pred_entry)
        bits.write(1, state.pred_entry_known)
    if layout.feed_grid:
        bits.write(layout.feed_grid * layout.feed_grid, state.feed_elim)
    if layout.pred_grid:
        bits.write(layout.pred_grid * layout.pred_grid, state.pred_elim)
    size = (layout.bits + 7) // 8
    memory[:size] = bits.value.to_bytes(size, "little")


# ---------------------------------------------------------------------------
# Geometry helpers (torus)
# ---------------------------------------------------------------------------


def _delta(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    """Shortest signed displacement from a to b, per axis."""
    return torus_delta(a[0], b[0]), torus_delta(a[1], b[1])


def _shift(point: tuple[float, float], dx: float, dy: float) -> tuple[float, float]:
    return wrap(point[0] + dx), wrap(point[1] + dy)


# ---------------------------------------------------------------------------
# Zone-centre refinement
# ---------------------------------------------------------------------------

_CROSSING_PULL = 0.5  # how far toward the crossing-implied centre we move
_FIRST_SIGHT_LEAD = 0.8  # centre guessed this far ahead of the entry point


def _refine_centre(
    centre: tuple[float, float],
    pos: tuple[float, float],
    velocity: tuple[float, float],
    inside: bool,
    was_inside: bool,
) -> tuple[float, float]:
    """Nudge a zone-centre estimate until it agrees with today's sensor.

    On a boundary crossing, the boundary lies halfway along yesterday's
    step; the centre is one radius from that midpoint, in the direction
    from the old centre. If the sensor contradicts the estimate outright,
    the centre is moved onto the boundary.
    """
    cx, cy = centre
    if inside != was_inside:
        # Midpoint of yesterday's step, where the boundary was crossed.
        mx, my = pos[0] - velocity[0] / 2.0, pos[1] - velocity[1] / 2.0
        dx, dy = torus_delta(mx, cx), torus_delta(my, cy)
        length = hypot(dx, dy)
        if length > 1e-9:
            tx, ty = mx + dx / length * ZONE_RADIUS, my + dy / length * ZONE_RADIUS
            cx += _CROSSING_PULL * torus_delta(cx, tx)
            cy += _CROSSING_PULL * torus_delta(cy, ty)
    dx, dy = torus_delta(pos[0], cx), torus_delta(pos[1], cy)
    distance = hypot(dx, dy)
    if distance > 1e-9 and (distance > ZONE_RADIUS) == inside:
        # Estimate contradicts the sensor: put the centre on the boundary.
        scale = ZONE_RADIUS / distance
        cx, cy = pos[0] + dx * scale, pos[1] + dy * scale
    return wrap(cx), wrap(cy)


def _first_estimate(
    pos: tuple[float, float], velocity: tuple[float, float], just_entered: bool
) -> tuple[float, float]:
    """First guess at a zone centre: ahead of the entry point."""
    if not just_entered:
        return pos
    length = hypot(*velocity)
    if length < 1e-9:
        return pos
    lead = _FIRST_SIGHT_LEAD * ZONE_RADIUS
    return (
        wrap(pos[0] + velocity[0] / length * lead),
        wrap(pos[1] + velocity[1] / length * lead),
    )


def _chord_centre(
    entry: tuple[float, float],
    exit_pt: tuple[float, float],
    velocity: tuple[float, float],
    fallback: tuple[float, float] | None,
) -> tuple[float, float] | None:
    """Centre from an entry/exit point pair (Group 3 chord-pair idea).

    The chord between the two boundary points, plus the zone radius, gives
    two candidate centres, one on each side of the chord. The centre is
    behind the exit direction, so pick the candidate on that side; if a
    previous estimate exists, prefer the candidate closer to it. Near-tangent
    pairs (chord under 60 km) are discarded: the geometry is too fragile.
    """
    dx, dy = torus_delta(exit_pt[0], entry[0]), torus_delta(exit_pt[1], entry[1])
    chord = hypot(dx, dy)
    if chord < 60.0 or chord > 2 * ZONE_RADIUS:
        return None
    mx, my = wrap(entry[0] + dx / 2.0), wrap(entry[1] + dy / 2.0)
    half = chord / 2.0
    dist = sqrt(max(0.0, ZONE_RADIUS * ZONE_RADIUS - half * half))
    nx, ny = -dy / chord, dx / chord
    c1 = (wrap(mx + nx * dist), wrap(my + ny * dist))
    c2 = (wrap(mx - nx * dist), wrap(my - ny * dist))
    if fallback is not None:
        d1 = hypot(*_delta(c1, fallback))
        d2 = hypot(*_delta(c2, fallback))
        return c1 if d1 <= d2 else c2
    # No previous estimate: the centre is behind the exit direction.
    vlen = hypot(*velocity)
    if vlen < 1e-9:
        return c1
    dot1 = (torus_delta(c1[0], mx)) * velocity[0] + (torus_delta(c1[1], my)) * velocity[
        1
    ]
    return c1 if dot1 < 0 else c2


# ---------------------------------------------------------------------------
# Route planning: exact two-current routes on the torus
# ---------------------------------------------------------------------------

_PREDATOR_BUFFER = 20.0  # km added to the predator radius for estimate error
_DETOUR_RADIUS = ZONE_RADIUS + 70.0
_DETOUR_POINTS = 8
_WRAPS = (-OCEAN_SIZE, 0.0, OCEAN_SIZE)


@dataclass(frozen=True)
class Route:
    depth: int  # what to ride today
    days: float  # travel time
    cost: float  # travel time plus the predator penalty


def _pair_routes(
    velocities: dict[int, tuple[float, float]], targets: list[tuple[float, float]]
):
    """Yield (days, first depth, days on first, second depth, days on second)
    for every way to reach any target with two currents."""
    pairs = []
    for (i, u), (j, v) in combinations(velocities.items(), 2):
        det = u[0] * v[1] - u[1] * v[0]
        if abs(det) > 1e-6:
            pairs.append((i, u, j, v, det))
    for tx, ty in targets:
        for i, u, j, v, det in pairs:
            a = (tx * v[1] - ty * v[0]) / det
            if a < 0:
                continue
            b = (u[0] * ty - u[1] * tx) / det
            if b >= 0:
                yield a + b, i, a, j, b


def _wrapped_offsets(
    offset: tuple[float, float],
) -> list[tuple[float, float]]:
    return [(offset[0] + wx, offset[1] + wy) for wx in _WRAPS for wy in _WRAPS]


def _predator_days(
    start: tuple[float, float],
    step: tuple[float, float],
    days: float,
    pred: tuple[float, float],
) -> float:
    """Days of the leg `start + t*step` spent inside the predator zone.

    Analytic: intersect the straight leg with the predator circle, counting
    every wrapped copy of the circle that the leg can reach.
    """
    if days <= 0:
        return 0.0
    radius = ZONE_RADIUS + _PREDATOR_BUFFER
    dx, dy = step[0] * days, step[1] * days
    length2 = dx * dx + dy * dy
    if length2 < 1e-9:
        return 0.0
    rx, ry = _delta(start, pred)
    low_x, high_x = min(0.0, dx) - radius, max(0.0, dx) + radius
    low_y, high_y = min(0.0, dy) - radius, max(0.0, dy) + radius
    total = 0.0
    x = rx + OCEAN_SIZE * -((rx - low_x) // OCEAN_SIZE)
    while x <= high_x:
        y = ry + OCEAN_SIZE * -((ry - low_y) // OCEAN_SIZE)
        while y <= high_y:
            along = (x * dx + y * dy) / length2
            gap2 = x * x + y * y - along * along * length2
            if gap2 < radius * radius:
                half = sqrt(max(0.0, (radius * radius - gap2) / length2))
                total += max(0.0, min(1.0, along + half) - max(0.0, along - half))
            y += OCEAN_SIZE
        x += OCEAN_SIZE
    return total * days


def _best_direct(
    start: tuple[float, float],
    offsets: list[tuple[float, float]],
    velocities: dict[int, tuple[float, float]],
    pred: tuple[float, float] | None,
    weight: float,
) -> Route | None:
    routes = _pair_routes(velocities, offsets)
    if pred is None:
        best = min(routes, default=None)
        if best is None:
            return None
        days, i, a, j, _ = best
        return Route(i if a >= 0.5 else j, days, days)
    best: Route | None = None
    for days, i, a, j, b in sorted(routes):
        if best is not None and days >= best.cost:
            break  # penalties only add, so nothing later can win
        first_i = i if a >= 0.5 else j
        first_j = j if b >= 0.5 else i
        for first, u, s, v, t in ((first_i, i, a, j, b), (first_j, j, b, i, a)):
            vu, vv = velocities[u], velocities[v]
            corner = (start[0] + vu[0] * s, start[1] + vu[1] * s)
            risk = _predator_days(start, vu, s, pred)
            risk += _predator_days(corner, vv, t, pred)
            cost = days + weight * risk
            if best is None or cost < best.cost:
                best = Route(first, days, cost)
    return best


def plan_route(
    pos: tuple[float, float],
    aims: list[tuple[float, float]],
    velocities: dict[int, tuple[float, float]],
    pred: tuple[float, float] | None = None,
    weight: float = 0.0,
) -> Route | None:
    """Cheapest route from `pos` to any aim point, predator-aware."""
    offsets = [w for aim in aims for w in _wrapped_offsets(_delta(pos, aim))]
    best = _best_direct(pos, offsets, velocities, pred, weight)
    if best is None:
        # Currents point into a narrow cone: allow more laps of the torus.
        far = tuple(k * OCEAN_SIZE for k in range(-4, 5))
        offsets = [
            (o[0] + wx, o[1] + wy)
            for aim in aims
            for o in [_delta(pos, aim)]
            for wx in far
            for wy in far
        ]
        best = _best_direct(pos, offsets, velocities, pred, weight)
    if pred is None or (best is not None and best.cost <= best.days + 1e-9):
        return best
    # Direct route is risky: try going around the predator zone.
    for k in range(_DETOUR_POINTS):
        angle = 2 * pi * k / _DETOUR_POINTS
        via = (
            pred[0] + _DETOUR_RADIUS * cos(angle),
            pred[1] + _DETOUR_RADIUS * sin(angle),
        )
        if hypot(*_delta(pos, via)) < 40:
            continue
        leg1 = _best_direct(
            pos, _wrapped_offsets(_delta(pos, via)), velocities, pred, weight
        )
        if leg1 is None or (best is not None and leg1.cost >= best.cost):
            continue
        leg2 = _best_direct(
            via,
            [w for aim in aims for w in _wrapped_offsets(_delta(via, aim))],
            velocities,
            pred,
            weight,
        )
        if leg2 is None:
            continue
        cost = leg1.cost + leg2.cost
        if best is None or cost < best.cost:
            best = Route(leg1.depth, leg1.days + leg2.days, cost)
    return best


def _greedy(
    pos: tuple[float, float],
    target: tuple[float, float],
    velocities: dict[int, tuple[float, float]],
) -> Route:
    """Fallback when no mix of the known currents reaches the target."""
    depth = min(
        velocities.items(),
        key=lambda item: hypot(
            *_delta((pos[0] + item[1][0], pos[1] + item[1][1]), target)
        ),
    )[0]
    return Route(depth, float("inf"), float("inf"))


def _min_drift(velocities: dict[int, tuple[float, float]]) -> tuple[float, float]:
    """Slowest average velocity any mix of the currents can achieve.

    The point of the currents' convex hull closest to zero; (0, 0) means
    the jellyfish can hold station.
    """
    vs = list(velocities.values())
    for a, b, c in combinations(vs, 3):
        sides = [p[0] * q[1] - p[1] * q[0] for p, q in ((a, b), (b, c), (c, a))]
        if all(s > 0 for s in sides) or all(s < 0 for s in sides):
            return 0.0, 0.0
    best = min(vs, key=lambda v: hypot(*v))
    for a, b in combinations(vs, 2):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length2 = dx * dx + dy * dy
        if length2 < 1e-9:
            continue
        t = max(0.0, min(1.0, -(a[0] * dx + a[1] * dy) / length2))
        point = (a[0] + t * dx, a[1] + t * dy)
        if hypot(*point) < hypot(*best):
            best = point
    return best


def _safe_anchor(
    centre: tuple[float, float],
    pred: tuple[float, float] | None,
    strong: bool = False,
) -> tuple[float, float]:
    """Where to wait inside a zone: its centre, shifted away from predators.

    Strong mode (32+ B, exact predator centre from chord-pair) shifts the
    anchor away even when the zones do not overlap, keeping more margin
    from the predator edge while dwelling.
    """
    if pred is None:
        return centre
    dx, dy = _delta(pred, centre)
    distance = hypot(dx, dy)
    if distance < 1e-6:
        return centre
    if strong and distance < 3 * ZONE_RADIUS:
        shift = min(0.5 * ZONE_RADIUS, (3 * ZONE_RADIUS - distance) / 4)
    else:
        shift = (ZONE_RADIUS * 2 - distance) / 2
        if shift <= 0:
            return centre
        shift = min(shift, 0.6 * ZONE_RADIUS)
    return centre[0] + dx / distance * shift, centre[1] + dy / distance * shift


def _dwell(
    pos: tuple[float, float],
    centre: tuple[float, float],
    velocities: dict[int, tuple[float, float]],
    pred: tuple[float, float] | None = None,
    strong_anchor: bool = False,
) -> int:
    """Depth that keeps the jellyfish in the zone for as long as possible."""
    anchor = _safe_anchor(centre, pred, strong=strong_anchor)
    drift = _min_drift(velocities)
    speed = hypot(*drift)

    def score(item: tuple[int, tuple[float, float]]) -> float:
        _, v = item
        after = (pos[0] + v[0], pos[1] + v[1])
        ax, ay = _delta(anchor, after)
        if speed < 1e-6:
            value = hypot(ax, ay)
        else:
            ux, uy = drift[0] / speed, drift[1] / speed
            value = v[0] * ux + v[1] * uy + 0.2 * abs(ax * uy - ay * ux)
        if (
            pred is not None
            and hypot(*_delta(pred, after)) <= ZONE_RADIUS + _PREDATOR_BUFFER
        ):
            value += 100.0
        return value

    return min(velocities.items(), key=score)[0]


def _escape(
    pos: tuple[float, float],
    pred: tuple[float, float],
    velocities: dict[int, tuple[float, float]],
    goal: tuple[float, float] | None = None,
) -> int:
    """Depth that leaves the predator zone soonest (ties: closer to goal)."""
    rx, ry = _delta(pred, pos)
    radius = ZONE_RADIUS + _PREDATOR_BUFFER

    def score(item: tuple[int, tuple[float, float]]) -> tuple[float, float]:
        _, (vx, vy) = item
        speed2 = vx * vx + vy * vy
        along = rx * vx + ry * vy
        root = along * along - speed2 * (rx * rx + ry * ry - radius * radius)
        days = (-along + sqrt(max(0.0, root))) / speed2 if speed2 > 0 else 99.0
        to_goal = 0.0
        if goal is not None:
            to_goal = hypot(*_delta((pos[0] + vx, pos[1] + vy), goal))
        return max(1.0, days), to_goal

    return min(velocities.items(), key=score)[0]


# ---------------------------------------------------------------------------
# The brain
# ---------------------------------------------------------------------------

_FIRST_SUMMER_DAY = 91
_FIRST_WINTER_DAY = 271
_MIN_ZONE_SEPARATION = 2 * ZONE_RADIUS
_WAYPOINT_REACHED = 120.0


class DeadReckoningBrain:
    """Navigate by dead reckoning: breeding is the origin, position is tracked,
    routes are exact two-current plans. Used at 8+ bytes."""

    # Gene-driven behaviour knobs (decoded from the gene bits when present).
    predator_weight = 8.0  # cost of one predator day, in travel days
    route_margin = 5.0  # spare days demanded before a seasonal deadline
    aim_fraction = 0.5  # aim this far into the zone (fraction of radius)
    invalidate_estimate = True  # discard a centre a new reading contradicts
    chord_pair = True  # centre from an entry/exit point pair (16+ B only)

    def __init__(self, rng: random.Random, memory_size: int) -> None:
        self.rng = rng
        self.layout = layout_for(memory_size)
        # 32+ B: exact predator centre (chord-pair) supports stronger
        # predator avoidance in dwell anchor and route pricing.
        self.strong_anchor = bool(self.layout.pred_entry)
        if self.layout.pred_entry:
            self.predator_weight = 20.0

    def choose_depth(self, s: JellyfishSnapshot) -> Depth:
        layout = self.layout
        original = s.birth_year == 1 and s.birth_day_of_year == 1
        founder = original and s.age_days == 0
        newborn = not original and s.age_days == 1
        state = _load(s.memory, layout)
        if founder:
            state.was_breed = True
        elif not newborn:
            # Dead reckoning: we moved by yesterday's velocity. A newborn
            # is born where the parent stood, so there is no drift to add.
            state.pos = _shift(state.pos, s.velocity[0], s.velocity[1])

        self._learn_heading(s, state)
        self._observe_zones(s, state, first_turn=founder or newborn)
        self._update_grids(s, state)
        depth = self._choose(s, state)

        state.was_feed = s.in_feeding_zone
        state.was_breed = s.in_breeding_zone
        state.was_pred = s.in_predator_zone
        _save(s.memory, layout, state, self.rng)
        return Depth(depth)

    @staticmethod
    def _learn_heading(s: JellyfishSnapshot, state: DRState) -> None:
        headings = list(state.headings)
        headings[s.depth] = s.heading
        state.headings = tuple(headings)

    def _observe_zones(
        self, s: JellyfishSnapshot, state: DRState, first_turn: bool
    ) -> None:
        velocity = (0.0, 0.0) if first_turn else s.velocity
        crossed_into_feed = s.in_feeding_zone and not state.was_feed
        was_feed = s.in_feeding_zone if first_turn else state.was_feed
        was_breed = s.in_breeding_zone if first_turn else state.was_breed
        was_pred = s.in_predator_zone if first_turn else state.was_pred

        # The breeding centre is the origin: correcting it shifts everything.
        if s.in_breeding_zone or was_breed:
            moved = _refine_centre(
                (0.0, 0.0), state.pos, velocity, s.in_breeding_zone, was_breed
            )
            shift = _delta((0.0, 0.0), moved)
            state.pos = _shift(state.pos, -shift[0], -shift[1])
            state.feed = _shift(state.feed, -shift[0], -shift[1])
            if state.pred is not None:
                state.pred = _shift(state.pred, -shift[0], -shift[1])
            if state.entry_known:
                state.entry = _shift(state.entry, -shift[0], -shift[1])
            if state.pred_entry_known:
                state.pred_entry = _shift(state.pred_entry, -shift[0], -shift[1])

        # Chord-pair centres (Group 3 idea, 16+ B only): record the entry
        # boundary point when crossing into the feeding zone; on exit, the
        # entry/exit chord pins the centre far better than one crossing.
        if self.layout.entry and self.chord_pair:
            if crossed_into_feed:
                state.entry = (
                    wrap(state.pos[0] - velocity[0] / 2.0),
                    wrap(state.pos[1] - velocity[1] / 2.0),
                )
                state.entry_known = True
            elif was_feed and not s.in_feeding_zone and state.entry_known:
                exit_pt = (
                    wrap(state.pos[0] - velocity[0] / 2.0),
                    wrap(state.pos[1] - velocity[1] / 2.0),
                )
                centre = _chord_centre(
                    state.entry,
                    exit_pt,
                    velocity,
                    state.feed if state.feed_known else None,
                )
                if centre is not None:
                    state.feed = centre
                    state.feed_known = True
                state.entry_known = False

        if state.feed_known:
            # Invalidation (Group 5 idea): if our position says we are well
            # inside the estimated feeding zone but we are actually outside
            # it, the centre is wrong. Forget it and search again.
            dist = hypot(state.pos[0] - state.feed[0], state.pos[1] - state.feed[1])
            if (
                self.invalidate_estimate
                and not s.in_feeding_zone
                and dist < 0.5 * ZONE_RADIUS
            ):
                state.feed = (0.0, 0.0)
                state.feed_known = False
            else:
                state.feed = _refine_centre(
                    state.feed, state.pos, velocity, s.in_feeding_zone, was_feed
                )
        elif s.in_feeding_zone:
            state.feed = _first_estimate(state.pos, velocity, crossed_into_feed)
            state.feed_known = True

        if self.layout.pred:
            if state.pred is not None:
                state.pred = _refine_centre(
                    state.pred, state.pos, velocity, s.in_predator_zone, was_pred
                )
            elif s.in_predator_zone:
                state.pred = _first_estimate(state.pos, velocity, not was_pred)

        # Predator chord-pair (32+ B): same entry/exit pin as feeding, so
        # the predator centre is exact enough for the strong anchor and
        # heavier route pricing.
        if self.layout.pred_entry and self.chord_pair:
            if s.in_predator_zone and not was_pred:
                state.pred_entry = (
                    wrap(state.pos[0] - velocity[0] / 2.0),
                    wrap(state.pos[1] - velocity[1] / 2.0),
                )
                state.pred_entry_known = True
            elif was_pred and not s.in_predator_zone and state.pred_entry_known:
                exit_pt = (
                    wrap(state.pos[0] - velocity[0] / 2.0),
                    wrap(state.pos[1] - velocity[1] / 2.0),
                )
                centre = _chord_centre(state.pred_entry, exit_pt, velocity, state.pred)
                if centre is not None:
                    state.pred = centre
                state.pred_entry_known = False

    def _velocities(
        self, s: JellyfishSnapshot, state: DRState
    ) -> dict[int, tuple[float, float]]:
        velocities: dict[int, tuple[float, float]] = {}
        for depth, heading in zip(Depth, state.headings):
            if heading is not None:
                angle = heading * pi / 180.0
                velocities[int(depth)] = (
                    depth.speed * sin(angle),
                    -depth.speed * cos(angle),
                )
        velocities[int(s.depth)] = s.velocity
        return velocities

    def _route(
        self,
        state: DRState,
        centre: tuple[float, float],
        velocities: dict[int, tuple[float, float]],
    ) -> Route:
        """Route to a zone, aiming for whichever part of it is quickest."""
        dx, dy = _delta(state.pos, centre)
        distance = hypot(dx, dy) or 1.0
        reach = self.aim_fraction * ZONE_RADIUS
        near = (
            centre[0] + dx / distance * reach,
            centre[1] + dy / distance * reach,
        )
        aims = [centre, near]
        drift = _min_drift(velocities)
        speed = hypot(*drift)
        if speed > 1e-6:
            # Cannot hover: arriving upstream gives the longest stay.
            aims = [
                (
                    centre[0] - drift[0] / speed * reach,
                    centre[1] - drift[1] / speed * reach,
                ),
                centre,
            ]
        route = plan_route(
            state.pos, aims, velocities, state.pred, self.predator_weight
        )
        return route or _greedy(state.pos, centre, velocities)

    def _update_grids(self, s: JellyfishSnapshot, state: DRState) -> None:
        """Bayesian elimination grids for zone centres (64+ B).

        A cell is eliminated when its centre contradicts today's sensor:
        inside the zone, the centre cannot be more than a radius away;
        outside, it cannot be less than a radius away. Margins keep
        position error from eliminating the true cell. Newborns inherit
        the grids, so the lineage shares what it has ruled out.
        """
        for side, inside, attr in (
            (self.layout.feed_grid, s.in_feeding_zone, "feed_elim"),
            (self.layout.pred_grid, s.in_predator_zone, "pred_elim"),
        ):
            if not side:
                continue
            cell = OCEAN_SIZE / side
            margin = 0.7 * cell
            elim = getattr(state, attr)
            for idx in range(side * side):
                if (elim >> idx) & 1:
                    continue
                centre = ((idx % side + 0.5) * cell, (idx // side + 0.5) * cell)
                dist = hypot(*_delta(state.pos, centre))
                if (
                    inside
                    and dist > ZONE_RADIUS + margin
                    or not inside
                    and dist < ZONE_RADIUS - margin
                ):
                    elim |= 1 << idx
            setattr(state, attr, elim)

    def _grid_waypoint(self, state: DRState) -> tuple[float, float] | None:
        """Densest possible feeding-centre region (64+ B)."""
        side = self.layout.feed_grid
        if not side:
            return None
        cell = OCEAN_SIZE / side
        best = None
        best_score = None
        for idx in range(side * side):
            if (state.feed_elim >> idx) & 1:
                continue
            centre = ((idx % side + 0.5) * cell, (idx // side + 0.5) * cell)
            if hypot(*_delta((0.0, 0.0), centre)) < _MIN_ZONE_SEPARATION:
                continue
            dist = hypot(*_delta(state.pos, centre))
            if dist < 2 * _WAYPOINT_REACHED:
                continue
            i, j = idx % side, idx // side
            density = 0
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    n = ((j + dj) % side) * side + (i + di) % side
                    if not (state.feed_elim >> n) & 1:
                        density += 1
            score = (density, -dist)
            if best_score is None or score > best_score:
                best, best_score = centre, score
        if best is None:
            return None
        jitter = cell / 4.0
        return (
            wrap(best[0] + self.rng.uniform(-jitter, jitter)),
            wrap(best[1] + self.rng.uniform(-jitter, jitter)),
        )

    def _seek_feeding(
        self, state: DRState, velocities: dict[int, tuple[float, float]]
    ) -> int:
        if state.feed_known:
            return self._route(state, state.feed, velocities).depth
        # Explore: the feeding zone is at least two radii from breeding.
        here = hypot(*_delta(state.pos, state.feed))
        from_breed = hypot(*_delta((0.0, 0.0), state.feed))
        if here < _WAYPOINT_REACHED or from_breed < _MIN_ZONE_SEPARATION:
            if (
                self.layout.feed_grid
                and (grid_wp := self._grid_waypoint(state)) is not None
            ):
                state.feed = grid_wp
            else:
                while True:
                    waypoint = (
                        self.rng.uniform(0, OCEAN_SIZE),
                        self.rng.uniform(0, OCEAN_SIZE),
                    )
                    if (
                        hypot(*_delta((0.0, 0.0), waypoint)) >= _MIN_ZONE_SEPARATION
                        and hypot(*_delta(state.pos, waypoint)) >= 2 * _WAYPOINT_REACHED
                    ):
                        break
                state.feed = waypoint
        route = plan_route(
            state.pos,
            [state.feed],
            velocities,
            state.pred,
            self.predator_weight,
        )
        return route.depth if route else int(Depth.SURFACE)

    def _choose(self, s: JellyfishSnapshot, state: DRState) -> int:
        for depth, heading in zip(Depth, state.headings):
            if heading is None:
                return depth  # visit each current once to learn its direction

        velocities = self._velocities(s, state)
        breed = (0.0, 0.0)  # breeding centre is the origin
        capacity = s.reproduction_capacity
        to_breed = s.season in (Season.FALL, Season.WINTER) and capacity > 0

        if s.in_predator_zone and state.pred is not None:
            goal = breed if to_breed else state.feed
            return _escape(state.pos, state.pred, velocities, goal)

        if s.season == Season.SUMMER:
            if s.in_feeding_zone:
                return _dwell(
                    state.pos,
                    state.feed,
                    velocities,
                    state.pred,
                    strong_anchor=self.strong_anchor,
                )
            return self._seek_feeding(state, velocities)

        hover = hypot(*_min_drift(velocities)) < 1e-6
        if to_breed:
            if s.in_breeding_zone:
                return _dwell(
                    state.pos,
                    breed,
                    velocities,
                    state.pred,
                    strong_anchor=self.strong_anchor,
                )
            early = s.season == Season.FALL and s.in_feeding_zone and hover
            if early:
                route = self._route(state, breed, velocities)
                days_left = _FIRST_WINTER_DAY - s.day_of_year
                if route.days + self.route_margin < days_left:
                    return _dwell(
                        state.pos,
                        state.feed,
                        velocities,
                        state.pred,
                        strong_anchor=self.strong_anchor,
                    )
            return self._route(state, breed, velocities).depth

        # Nothing left to spawn: the next deadline is the start of summer.
        if s.in_feeding_zone and hover:
            return _dwell(
                state.pos,
                state.feed,
                velocities,
                state.pred,
                strong_anchor=self.strong_anchor,
            )
        if not state.feed_known:
            return self._seek_feeding(state, velocities)
        route = self._route(state, state.feed, velocities)
        if s.in_breeding_zone:
            days_left = (_FIRST_SUMMER_DAY - s.day_of_year) % DAYS_PER_YEAR
            if route.days + self.route_margin < days_left:
                return _dwell(
                    state.pos,
                    breed,
                    velocities,
                    state.pred,
                    strong_anchor=self.strong_anchor,
                )
        if s.in_feeding_zone:
            return _dwell(
                state.pos,
                state.feed,
                velocities,
                state.pred,
                strong_anchor=self.strong_anchor,
            )
        return route.depth
