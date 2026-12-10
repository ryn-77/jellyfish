"""Route planning on the torus using combinations of currents.

A displacement D is covered by spending a >= 0 days on one current and b >= 0
days on another with a*v_i + b*v_j = D (the "projection" of D onto that pair of
currents). The order of the two legs is free, which we use to steer around
predators; a detour through a waypoint chains up to four currents.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import cos, hypot, pi, sin, sqrt

from core.constants import OCEAN_SIZE, ZONE_RADIUS
from core.geometry import torus_delta

Vector = tuple[float, float]
Velocities = dict[int, Vector]  # depth value -> velocity

PREDATOR_BUFFER = 15.0  # km added to the predator radius to cover estimate error
DETOUR_RADIUS = ZONE_RADIUS + 70.0
DETOUR_POINTS = 8
WRAPS = (-OCEAN_SIZE, 0.0, OCEAN_SIZE)
SAFE_RINGS = (0.45, 0.8)  # sample radii inside a threatened zone (x radius)
SAFE_ANGLES = 8


@dataclass(frozen=True)
class Route:
    depth: int  # what to ride today
    days: float  # travel time
    cost: float  # travel time plus the predator penalty


def delta(a: Vector, b: Vector) -> Vector:
    return torus_delta(a[0], b[0]), torus_delta(a[1], b[1])


def safe_aims(center: Vector, aims: list[Vector], pred: Vector | None) -> list[Vector]:
    """Aim points in the part of a zone that the predator zone does not cover.

    Returns `aims` untouched when the two zones do not meet. Otherwise the
    covered aims are dropped and points sampled across the whole zone are added.
    """
    reach = ZONE_RADIUS + PREDATOR_BUFFER
    if pred is None or hypot(*delta(center, pred)) >= ZONE_RADIUS + reach:
        return aims
    points = list(aims)
    for ring in SAFE_RINGS:
        for k in range(SAFE_ANGLES):
            angle = 2 * pi * k / SAFE_ANGLES
            points.append(
                (
                    center[0] + ring * ZONE_RADIUS * cos(angle),
                    center[1] + ring * ZONE_RADIUS * sin(angle),
                )
            )
    # prefer a buffer for estimation error, but a thin sliver beats nothing
    for limit in (reach, ZONE_RADIUS):
        safe = [p for p in points if hypot(*delta(pred, p)) > limit]
        if safe:
            return safe
    return aims


def _pair_solutions(velocities: Velocities, targets: list[Vector]):
    """Yield (days, i, a, j, b) for every way to reach any target offset."""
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


def _wrapped(offset: Vector, wraps=WRAPS) -> list[Vector]:
    return [(offset[0] + wx, offset[1] + wy) for wx in wraps for wy in wraps]


def predator_days(start: Vector, step: Vector, days: float, pred: Vector) -> float:
    """Days of the straight leg `start + t*step` spent in the predator zone."""
    if days <= 0:
        return 0.0
    radius = ZONE_RADIUS + PREDATOR_BUFFER
    dx, dy = step[0] * days, step[1] * days
    length2 = dx * dx + dy * dy
    if length2 < 1e-9:
        return 0.0
    # predator centre relative to the start, plus every wrapped copy in range
    rx, ry = delta(start, pred)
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
                half = sqrt((radius * radius - gap2) / length2)
                total += max(0.0, min(1.0, along + half) - max(0.0, along - half))
            y += OCEAN_SIZE
        x += OCEAN_SIZE
    return total * days


def _best_direct(
    start: Vector,
    offsets: list[Vector],
    velocities: Velocities,
    pred: Vector | None,
    weight: float,
    deadline: float | None = None,
) -> Route | None:
    solutions = _pair_solutions(velocities, offsets)
    if deadline is not None:
        # Reuse existing two-current solutions; no extra search or stored state.
        best = None
        for days, i, a, j, b in solutions:
            if days > deadline or days < 0.5:
                continue
            for u, duration, v, remaining in ((i, a, j, b), (j, b, i, a)):
                if duration < 0.5:
                    continue
                risk = 0.0
                if pred is not None:
                    vu = velocities[u]
                    corner = (start[0] + vu[0] * duration, start[1] + vu[1] * duration)
                    risk = predator_days(start, vu, duration, pred)
                    risk += predator_days(corner, velocities[v], remaining, pred)
                if risk > 1e-9:
                    continue
                if best is None or days > best.days:
                    best = Route(u, days, days)
        return best
    if pred is None:
        found = min(solutions, default=None)
        if found is None:
            return None
        days, i, a, j, _ = found
        return Route(i if a >= 0.5 else j, days, days)
    best: Route | None = None
    for days, i, a, j, b in sorted(solutions):
        if best is not None and days >= best.cost:
            break  # penalties only add, so nothing later can win
        first_i = i if a >= 0.5 else j
        first_j = j if b >= 0.5 else i
        for first, u, s, v, t in ((first_i, i, a, j, b), (first_j, j, b, i, a)):
            vu, vv = velocities[u], velocities[v]
            corner = (start[0] + vu[0] * s, start[1] + vu[1] * s)
            risk = predator_days(start, vu, s, pred)
            risk += predator_days(corner, vv, t, pred)
            cost = days + weight * risk
            if best is None or cost < best.cost:
                best = Route(first, days, cost)
    return best


def plan(
    pos: Vector,
    aims: list[Vector],
    velocities: Velocities,
    pred: Vector | None = None,
    weight: float = 0.0,
    deadline: float | None = None,
) -> Route | None:
    """Cheapest route from `pos` to any of the aim points.

    With a deadline, prefer the longest predator-free route that still makes it.
    If there is none, weigh travel time against predator exposure as usual.
    """
    offsets = [w for aim in aims for w in _wrapped(delta(pos, aim))]
    if deadline is not None:
        timed = _best_direct(pos, offsets, velocities, pred, weight, deadline)
        if timed is not None:
            return timed
    best = _best_direct(pos, offsets, velocities, pred, weight)
    if best is None:
        # the currents point into a narrow cone: allow more laps of the torus
        far = tuple(k * OCEAN_SIZE for k in range(-4, 5))
        offsets = [w for aim in aims for w in _wrapped(delta(pos, aim), far)]
        best = _best_direct(pos, offsets, velocities, pred, weight)
    if pred is None or (best is not None and best.cost <= best.days + 1e-9):
        return best
    # The direct route is risky: try going through a point beside the predator.
    for k in range(DETOUR_POINTS):
        angle = 2 * pi * k / DETOUR_POINTS
        via = (
            pred[0] + DETOUR_RADIUS * cos(angle),
            pred[1] + DETOUR_RADIUS * sin(angle),
        )
        if hypot(*delta(pos, via)) < 40:
            continue
        leg1 = _best_direct(pos, _wrapped(delta(pos, via)), velocities, pred, weight)
        if leg1 is None or (best is not None and leg1.cost >= best.cost):
            continue
        leg2 = _best_direct(
            via,
            [w for aim in aims for w in _wrapped(delta(via, aim))],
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


def greedy(pos: Vector, target: Vector, velocities: Velocities) -> Route:
    """Fallback when no mix of the known currents reaches the target."""

    def distance(item: tuple[int, Vector]) -> float:
        v = item[1]
        return hypot(*delta((pos[0] + v[0], pos[1] + v[1]), target))

    depth = min(velocities.items(), key=distance)[0]
    return Route(depth, float("inf"), float("inf"))


def min_drift(velocities: Velocities) -> Vector:
    """Slowest average velocity any mix of the currents can achieve.

    This is the point of the currents' convex hull closest to zero; (0, 0)
    means the jellyfish can hold station.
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


def safe_anchor(center: Vector, pred: Vector | None) -> Vector:
    """Where to wait inside a zone: its centre, shifted away from predators."""
    if pred is None:
        return center
    dx, dy = delta(pred, center)
    distance = hypot(dx, dy)
    shift = (ZONE_RADIUS * 2 - distance) / 2
    if shift <= 0 or distance < 1e-6:
        return center
    shift = min(shift, 0.6 * ZONE_RADIUS)
    return center[0] + dx / distance * shift, center[1] + dy / distance * shift


def dwell(
    pos: Vector,
    center: Vector,
    velocities: Velocities,
    pred: Vector | None = None,
) -> int:
    """Depth that keeps the jellyfish in the zone for as long as possible."""
    anchor = safe_anchor(center, pred)
    drift = min_drift(velocities)
    speed = hypot(*drift)

    def score(item: tuple[int, Vector]) -> float:
        _, v = item
        after = (pos[0] + v[0], pos[1] + v[1])
        ax, ay = delta(anchor, after)
        if speed < 1e-6:
            value = hypot(ax, ay)
        else:
            # drift downstream as slowly as possible, staying on the diameter
            ux, uy = drift[0] / speed, drift[1] / speed
            value = v[0] * ux + v[1] * uy + 0.2 * abs(ax * uy - ay * ux)
        if (
            pred is not None
            and hypot(*delta(pred, after)) <= ZONE_RADIUS + PREDATOR_BUFFER
        ):
            value += 100.0
        return value

    return min(velocities.items(), key=score)[0]


def escape(
    pos: Vector,
    pred: Vector,
    velocities: Velocities,
    goal: Vector | None = None,
) -> int:
    """Depth that leaves the predator zone soonest (ties: closer to goal)."""
    rx, ry = delta(pred, pos)
    radius = ZONE_RADIUS + PREDATOR_BUFFER

    def score(item: tuple[int, Vector]) -> tuple[float, float]:
        _, (vx, vy) = item
        speed2 = vx * vx + vy * vy
        along = rx * vx + ry * vy
        root = along * along - speed2 * (rx * rx + ry * ry - radius * radius)
        days = (-along + sqrt(max(0.0, root))) / speed2
        to_goal = 0.0
        if goal is not None:
            to_goal = hypot(*delta((pos[0] + vx, pos[1] + vy), goal))
        return max(1.0, days), to_goal

    return min(velocities.items(), key=score)[0]
