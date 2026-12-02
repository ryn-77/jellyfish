"""Group 2: compact map-and-commute jellyfish (see plan.md / implementation.md).

Learn the four currents, dead-reckon from the founder's birthplace, find the
zones, then feed in summer and breed in winter; offspring inherit the map.

* all state fits in REQUIRED_BYTES (31) bytes of bit-packed memory;
* departures are timed so jellyfish reach breeding just as winter starts;
* parents spawn at the point of the breeding zone closest (in travel days)
  to the feeding zone;
* a few behaviour genes are inherited with random mutation (a simple GA).

Sections:
  1. memory      - bit-packed state layout (JellyState)
  2. geometry    - torus maths, zone estimates, two-current routes
  3. Low memory    - runs below REQUIRED_BYTES; see low_memory.py
  4. player      - the Player2 decision logic
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from itertools import pairwise
from math import atan2, cos, hypot, pi, radians, sin

from core.action import Action
from core.depth import Depth
from core.player import Player
from core.seasons import Season
from core.snapshot import JellyfishSnapshot
from players.group2.low_memory import one_byte

OCEAN_SIZE = 1000.0
SPEEDS = tuple(d.speed for d in Depth)


# =========================================================================
# 1. Memory: bit-packed state
# =========================================================================

# (name, bits). Order is the on-memory order; append new fields at the end.
LAYOUT: tuple[tuple[str, int], ...] = (
    ("initialised", 1),
    ("known_headings", 4),  # one bit per depth
    ("feed_seen", 1),
    ("breed_seen", 1),
    ("pred_seen", 1),
    ("spawn_valid", 1),
    ("goal", 2),
    ("leg_a_depth", 2),
    ("leg_b_depth", 2),
    ("leg_a_days", 8),
    ("leg_b_days", 8),
    ("pos_x", 16),
    ("pos_y", 16),
    ("heading_0", 6),
    ("heading_1", 6),
    ("heading_2", 6),
    ("heading_3", 6),
    ("feed_x", 10),
    ("feed_y", 10),
    # Breeding points are offsets from the origin (the founder's birthplace,
    # which is inside the breeding zone), so they need fewer bits.
    ("breed_x", 8),
    ("breed_y", 8),
    ("pred_x", 10),
    ("pred_y", 10),
    ("feed_inside_x", 10),
    ("feed_inside_y", 10),
    ("breed_inside_x", 9),
    ("breed_inside_y", 9),
    ("spawn_x", 9),
    ("spawn_y", 9),
    ("explore_visited", 16),  # one bit per lattice waypoint
    ("gene_spawn_dir", 3),
    ("gene_spawn_radius", 2),
    ("gene_buffer", 3),
    # Chord tracking: one entry point shared by all zones.
    ("feed_was_inside", 1),
    ("breed_was_inside", 1),
    ("pred_was_inside", 1),
    ("chord_zone", 2),  # 0 = no chord in progress, else CHORD_ZONE_CODES
    ("chord_entry_x", 10),
    ("chord_entry_y", 10),
)

TOTAL_BITS = sum(bits for _, bits in LAYOUT)
REQUIRED_BYTES = (TOTAL_BITS + 7) // 8

POSITION_BITS = 16
COORD_BITS = 10
HEADING_BITS = 6
CHORD_ZONE_CODES = {"feed": 1, "breed": 2, "pred": 3}

# Points stored as signed offsets from the origin: prefix -> (bits, km per step).
#   breed:        true centre is within 200 km of the origin -> +-256 km range
#   breed_inside: any breeding-zone point is within 400 km   -> +-512 km range
#   spawn:        a point inside the breeding zone           -> +-512 km range
OFFSET_POINTS = {"breed": (8, 2.0), "breed_inside": (9, 2.0), "spawn": (9, 2.0)}
GENE_FIELDS = ("gene_spawn_dir", "gene_spawn_radius", "gene_buffer")
FIELD_BITS: dict[str, int] = dict(LAYOUT)


# ---------------------------------------------------------------- quantising
def encode_coord(value: float, bits: int) -> int:
    """Map a torus coordinate in [0, 1000) to an integer of `bits` bits."""
    steps = 1 << bits
    return round(value % OCEAN_SIZE / OCEAN_SIZE * steps) % steps


def decode_coord(code: int, bits: int) -> float:
    return code * OCEAN_SIZE / (1 << bits)


def encode_offset(value: float, bits: int, step: float) -> int:
    """Signed offset from the origin (shortest way round the torus), clamped."""
    offset = (value + OCEAN_SIZE / 2) % OCEAN_SIZE - OCEAN_SIZE / 2
    half = 1 << (bits - 1)
    return min(max(round(offset / step), -half), half - 1) + half


def decode_offset(code: int, bits: int, step: float) -> float:
    return ((code - (1 << (bits - 1))) * step) % OCEAN_SIZE


def encode_heading(degrees: float) -> int:
    steps = 1 << HEADING_BITS
    return round(degrees % 360 / 360 * steps) % steps


def decode_heading(code: int) -> float:
    return code * 360 / (1 << HEADING_BITS)


# ---------------------------------------------------------------- state
@dataclass
class JellyState:
    """Decoded memory. Attribute names match LAYOUT."""

    values: dict[str, int] = field(default_factory=dict)

    @classmethod
    def load(cls, memory: bytearray) -> JellyState:
        packed = int.from_bytes(memory[:REQUIRED_BYTES], "little")
        values = {}
        for name, bits in LAYOUT:
            values[name] = packed & ((1 << bits) - 1)
            packed >>= bits
        return cls(values)

    def save(self, memory: bytearray) -> None:
        packed = 0
        shift = 0
        for name, bits in LAYOUT:
            packed |= (self.values[name] & ((1 << bits) - 1)) << shift
            shift += bits
        memory[:REQUIRED_BYTES] = packed.to_bytes(REQUIRED_BYTES, "little")

    # Raw field access -------------------------------------------------
    def __getitem__(self, name: str) -> int:
        return self.values[name]

    def __setitem__(self, name: str, value: int) -> None:
        bits = FIELD_BITS[name]
        if not 0 <= value < (1 << bits):
            raise ValueError(f"{name}={value} does not fit in {bits} bits")
        self.values[name] = value

    # Typed helpers ----------------------------------------------------
    def position(self) -> tuple[float, float]:
        return (
            decode_coord(self["pos_x"], POSITION_BITS),
            decode_coord(self["pos_y"], POSITION_BITS),
        )

    def set_position(self, x: float, y: float) -> None:
        self["pos_x"] = encode_coord(x, POSITION_BITS)
        self["pos_y"] = encode_coord(y, POSITION_BITS)

    def point(self, prefix: str) -> tuple[float, float]:
        """A stored point such as 'feed', 'breed', 'spawn' or 'chord_entry'."""
        if prefix in OFFSET_POINTS:
            bits, step = OFFSET_POINTS[prefix]
            return (
                decode_offset(self[f"{prefix}_x"], bits, step),
                decode_offset(self[f"{prefix}_y"], bits, step),
            )
        return (
            decode_coord(self[f"{prefix}_x"], COORD_BITS),
            decode_coord(self[f"{prefix}_y"], COORD_BITS),
        )

    def set_point(self, prefix: str, x: float, y: float) -> None:
        if prefix in OFFSET_POINTS:
            bits, step = OFFSET_POINTS[prefix]
            self[f"{prefix}_x"] = encode_offset(x, bits, step)
            self[f"{prefix}_y"] = encode_offset(y, bits, step)
            return
        self[f"{prefix}_x"] = encode_coord(x, COORD_BITS)
        self[f"{prefix}_y"] = encode_coord(y, COORD_BITS)

    def heading_known(self, depth: int) -> bool:
        return bool(self["known_headings"] >> depth & 1)

    def all_headings_known(self) -> bool:
        return self["known_headings"] == 0b1111

    def heading(self, depth: int) -> float:
        return decode_heading(self[f"heading_{depth}"])

    def set_heading(self, depth: int, degrees: float) -> None:
        self[f"heading_{depth}"] = encode_heading(degrees)
        self["known_headings"] = self["known_headings"] | (1 << depth)


# =========================================================================
# 2. Geometry: torus maths, zone estimates and two-current routes
# =========================================================================
def delta(a: float, b: float) -> float:
    d = (b - a) % OCEAN_SIZE
    return d - OCEAN_SIZE if d > OCEAN_SIZE / 2 else d


def dist(x1: float, y1: float, x2: float, y2: float) -> float:
    return hypot(delta(x1, x2), delta(y1, y2))


@lru_cache(maxsize=64)
def min_drift(headings: tuple[float, ...]) -> tuple[float, float]:
    """Smallest average velocity any mix of currents can achieve."""
    vs = [velocity(h, s) for h, s in zip(headings, SPEEDS)]
    best = min(vs, key=lambda v: hypot(*v))
    for i, (ax, ay) in enumerate(vs):
        for bx, by in vs[i + 1 :]:
            ex, ey = bx - ax, by - ay
            length = ex * ex + ey * ey
            if length == 0:
                continue
            t = max(0.0, min(1.0, -(ax * ex + ay * ey) / length))
            p = (ax + t * ex, ay + t * ey)
            if hypot(*p) < hypot(*best):
                best = p
    if _origin_in_hull(vs):
        return 0.0, 0.0
    return best


def _origin_in_hull(vs: list[tuple[float, float]]) -> bool:
    angles = sorted(atan2(y, x) for x, y in vs)
    gaps = [b - a for a, b in pairwise(angles)]
    gaps.append(angles[0] + 2 * pi - angles[-1])
    return max(gaps) < pi


def velocity(heading: float, speed: float) -> tuple[float, float]:
    h = radians(heading)
    return speed * sin(h), -speed * cos(h)


ZONE_RADIUS = 200.0
PREDATOR_MARGIN = 20.0  # extra no-go ring around the estimated predator zone
PREDATOR_DAY_COST = 40.0  # travel days we would spend to avoid one predator day
MAX_SAFE_SHIFT = 170.0
INSIDE_MARGIN = 5.0  # keep the estimate a little inside a confirmed reading
MAX_LEG_DAYS = 255

Point = tuple[float, float]
Vector = tuple[float, float]


# ---------------------------------------------------------------- geometry
def move_toward(origin: Point, target: Point, distance: float) -> Point:
    """The point `distance` km from `origin` along the shortest path to `target`."""
    dx, dy = delta(origin[0], target[0]), delta(origin[1], target[1])
    length = hypot(dx, dy)
    if length < 1e-9:
        return origin
    return (
        (origin[0] + dx / length * distance) % OCEAN_SIZE,
        (origin[1] + dy / length * distance) % OCEAN_SIZE,
    )


def in_no_go(point: Point, predator: Point | None) -> bool:
    return predator is not None and dist(*point, *predator) <= (
        ZONE_RADIUS + PREDATOR_MARGIN
    )


def safe_point(centre: Point, predator: Point | None) -> Point:
    """Shift a zone target away from an overlapping predator zone."""
    if predator is None:
        return centre
    gap = dist(*centre, *predator)
    needed = ZONE_RADIUS + PREDATOR_MARGIN - gap
    if needed <= 0 or gap < 1e-9:
        return centre
    away = (2 * centre[0] - predator[0], 2 * centre[1] - predator[1])
    return move_toward(centre, away, min(needed, MAX_SAFE_SHIFT))


# ---------------------------------------------------------- zone estimate
def update_zone_estimate(
    estimate: Point | None,
    position: Point,
    inside: bool,
    heading_in: Vector,
    inside_point: Point | None = None,
) -> Point | None:
    """Projection update of a zone-centre estimate from one in/out reading.

    Inside  -> the true centre is within R: pull the estimate to within R.
    Outside -> the true centre is at least R away: push the estimate out to R.
    """
    if estimate is None:
        if not inside:
            return None
        # First entry: the centre is roughly ahead along the direction we came in.
        ahead = (position[0] + heading_in[0], position[1] + heading_in[1])
        return move_toward(position, ahead, ZONE_RADIUS * 0.5)

    gap = dist(*position, *estimate)
    if inside and gap > ZONE_RADIUS - INSIDE_MARGIN:
        return move_toward(position, estimate, ZONE_RADIUS - INSIDE_MARGIN)
    if not inside and gap < ZONE_RADIUS:
        if gap < 1e-6:
            # Standing on the estimate and outside: it is badly wrong. Use the
            # last confirmed inside point to choose a direction.
            if inside_point is None:
                return estimate
            return move_toward(position, inside_point, ZONE_RADIUS)
        away = (2 * estimate[0] - position[0], 2 * estimate[1] - position[1])
        return move_toward(position, away, ZONE_RADIUS)
    return estimate


MIN_CHORD_KM = 60.0  # shorter chords give a poorly conditioned centre


def chord_estimate(entry: Point, exit_: Point, estimate: Point | None) -> Point | None:
    """Centre from one straight pass through a circle of radius R.

    The centre lies on the chord's perpendicular bisector, sqrt(R^2 - h^2)
    from its midpoint (h = half the chord). Of the two such points, keep the
    one nearer the current estimate.
    """
    dx, dy = delta(entry[0], exit_[0]), delta(entry[1], exit_[1])
    length = hypot(dx, dy)
    if length < MIN_CHORD_KM or length > 2 * ZONE_RADIUS:
        return None
    mid = (entry[0] + dx / 2, entry[1] + dy / 2)
    offset = (ZONE_RADIUS**2 - (length / 2) ** 2) ** 0.5
    nx, ny = -dy / length, dx / length
    options = [
        ((mid[0] + nx * offset) % OCEAN_SIZE, (mid[1] + ny * offset) % OCEAN_SIZE),
        ((mid[0] - nx * offset) % OCEAN_SIZE, (mid[1] - ny * offset) % OCEAN_SIZE),
    ]
    if estimate is None:
        return options[0]
    return min(options, key=lambda c: dist(*c, *estimate))


# ---------------------------------------------------------------- routes
def _exposure(start: Point, v: Vector, days: int, predator: Point) -> int:
    """Approximate days of a straight leg spent in predator water."""
    stride = max(1, days // 25)
    hits = 0
    for t in range(0, days, stride):
        if in_no_go((start[0] + v[0] * t, start[1] + v[1] * t), predator):
            hits += stride
    return hits


def plan_route(
    start: Point, target: Point, vs: list[Vector], predator: Point | None
) -> tuple[int, int, int, int, int] | None:
    """Best two-current route to `target`, checking wrap-around images.

    Returns (depth_a, days_a, depth_b, days_b, total_days) or None.
    """
    dx, dy = delta(start[0], target[0]), delta(start[1], target[1])
    routes = []
    for wx in (-1, 0, 1):
        for wy in (-1, 0, 1):
            gx, gy = dx + wx * OCEAN_SIZE, dy + wy * OCEAN_SIZE
            for i in range(4):
                for j in range(i + 1, 4):
                    det = vs[i][0] * vs[j][1] - vs[i][1] * vs[j][0]
                    if abs(det) < 1e-6:
                        continue
                    p = (gx * vs[j][1] - gy * vs[j][0]) / det
                    q = (vs[i][0] * gy - vs[i][1] * gx) / det
                    if p < -0.5 or q < -0.5:
                        continue
                    na, nb = max(0, round(p)), max(0, round(q))
                    if 0 < na + nb and na <= MAX_LEG_DAYS and nb <= MAX_LEG_DAYS:
                        routes.append((na + nb, i, na, j, nb))
    if not routes:
        return None
    routes.sort()

    best, best_cost = None, float("inf")
    for total, i, na, j, nb in routes[:12]:
        for a, days_a, b, days_b in ((i, na, j, nb), (j, nb, i, na)):
            cost = float(total)
            if predator is not None:
                mid = (start[0] + vs[a][0] * days_a, start[1] + vs[a][1] * days_a)
                exposed = _exposure(start, vs[a], days_a, predator)
                exposed += _exposure(mid, vs[b], days_b, predator)
                cost += PREDATOR_DAY_COST * exposed
            if cost < best_cost:
                best, best_cost = (a, days_a, b, days_b, total), cost
        if predator is None:
            break
    return best


def hold_step(
    position: Point, target: Point, vs: list[Vector], predator: Point | None
) -> int:
    """Greedy step toward `target` with a two-day lookahead.

    A one-day lookahead stalls when every single move overshoots sideways;
    looking at pairs of days finds the combination that actually closes in.
    Moves into predator water are heavily penalised.
    """

    def landing(start: Point, depth: int) -> Point:
        return (start[0] + vs[depth][0], start[1] + vs[depth][1])

    def cost(first: int, second: int) -> float:
        day_one = landing(position, first)
        day_two = landing(day_one, second)
        penalty = 1000.0 * (in_no_go(day_one, predator) + in_no_go(day_two, predator))
        return dist(*day_two, *target) + 0.5 * dist(*day_one, *target) + penalty

    best_first, _ = min(
        ((a, b) for a in range(4) for b in range(4)), key=lambda pair: cost(*pair)
    )
    return best_first


# =========================================================================
# 3. Fallback for runs with too little memory
# =========================================================================
# See low_memory.py
# =========================================================================
# 4. Player
# =========================================================================

GOAL_WAIT, GOAL_FEED, GOAL_BREED, GOAL_EXPLORE = 0, 1, 2, 3

SUMMER_START, SUMMER_DAYS = 91, 90
FALL_START, WINTER_START = 181, 271
# The founder's birthplace (origin) is inside the breeding zone, so the true
# breeding centre is within one zone radius of the origin.
BREED_CENTRE_MAX_OFFSET = ZONE_RADIUS
SPAWN_GRACE_DAYS = 10  # after this many winter days, spawn anywhere in the zone
BREED_MID_DAY = WINTER_START + SPAWN_GRACE_DAYS / 2

ARRIVE_KM = 40.0
# Within this range, step greedily day by day instead of planning a route:
# whole-day rounding makes short two-leg routes loop around the torus.
GREEDY_RANGE_KM = 120.0
EXPLORE_ARRIVE_KM = 60.0
MAX_SWEEP_OFFSET = 170.0
FEED_MID_DAY = SUMMER_START + SUMMER_DAYS / 2

# Exploration lattice: 4 x 4 waypoints, 250 km apart, in the founder's frame.
LATTICE_SIDE = 4
LATTICE_SPACING = OCEAN_SIZE / LATTICE_SIDE

# Genes and their meaning.
SPAWN_RADIUS_FRACTIONS = (0.15, 0.25, 0.35, 0.45)
SPAWN_ROTATION_STEP = 11.25  # degrees per step of gene_spawn_dir around 4
SPAWN_CANDIDATES = 8
BUFFER_DAYS_PER_STEP = 3
MUTATION_RATE = 0.2


class Player2(Player):
    """Learn currents, map the zones in 31 bytes, then feed and breed."""

    def act(self, snapshot: JellyfishSnapshot) -> Action:
        s = snapshot
        if self.memory_size < REQUIRED_BYTES:
            return one_byte(self.rng, s)

        state = JellyState.load(s.memory)
        is_founder = s.birth_year == 1 and s.birth_day_of_year == 1
        if not state["initialised"]:
            self._initialise(state)

        position = self._update_position(state, s, is_founder)
        if not state.heading_known(s.depth):
            state.set_heading(s.depth, s.heading)
        self._observe_zones(state, position, s)
        if s.in_predator_zone:
            # The stored route was planned without this danger: replan around it.
            state["leg_a_days"] = state["leg_b_days"] = 0

        depth, reproduce = self._decide(state, position, s)
        if depth != s.depth:  # a chord is only valid along one straight leg
            state["chord_zone"] = 0
        state.save(s.memory)
        return Action(Depth(depth), reproduce=reproduce)

    # ----------------------------------------------------------- lifecycle
    def _initialise(self, state: JellyState) -> None:
        """Founder setup: birthplace is the origin and lies in the breeding zone."""
        state["initialised"] = 1
        state["breed_seen"] = 1
        # Offsets are stored with a bias, so (0, 0) must be written explicitly.
        state.set_point("breed", 0.0, 0.0)
        state.set_point("breed_inside", 0.0, 0.0)
        for gene in GENE_FIELDS:
            state[gene] = self.rng.randrange(1 << FIELD_BITS[gene])

    def _on_birth(self, state: JellyState) -> None:
        """Newborn: drop the parent's route, then mutate the inherited genes."""
        state["goal"] = GOAL_WAIT
        state["leg_a_days"] = state["leg_b_days"] = 0
        state["spawn_valid"] = 0
        state["chord_zone"] = 0
        for gene in GENE_FIELDS:
            if self.rng.random() < MUTATION_RATE:
                flipped_bit = 1 << self.rng.randrange(FIELD_BITS[gene])
                state[gene] = state[gene] ^ flipped_bit

    def _update_position(
        self, state: JellyState, s: JellyfishSnapshot, is_founder: bool
    ) -> tuple[float, float]:
        """Dead reckoning with the exact sensed velocity of yesterday's depth."""
        x, y = state.position()
        if s.age_days == 1 and not is_founder:
            self._on_birth(state)  # born yesterday: it did not drift
        elif s.age_days > 0:
            x, y = (x + s.velocity[0]) % OCEAN_SIZE, (y + s.velocity[1]) % OCEAN_SIZE
            state.set_position(x, y)
        return x, y

    # ------------------------------------------------------------- sensing
    def _observe_zones(
        self, state: JellyState, position: tuple[float, float], s: JellyfishSnapshot
    ) -> None:
        self._observe_chord(state, "feed", s.in_feeding_zone, position, s.velocity)
        self._observe_chord(state, "breed", s.in_breeding_zone, position, s.velocity)
        self._observe_chord(state, "pred", s.in_predator_zone, position, s.velocity)
        readings = (
            ("feed", s.in_feeding_zone, True),
            ("breed", s.in_breeding_zone, True),
            ("pred", s.in_predator_zone, False),
        )
        for zone, inside, keeps_inside_point in readings:
            seen = bool(state[f"{zone}_seen"])
            estimate = state.point(zone) if seen else None
            inside_point = (
                state.point(f"{zone}_inside") if seen and keeps_inside_point else None
            )
            updated = update_zone_estimate(
                estimate, position, inside, s.velocity, inside_point
            )
            if updated is not None:
                if zone == "breed":
                    updated = self._clamp_breed_centre(updated)
                state.set_point(zone, *updated)
                state[f"{zone}_seen"] = 1
            if inside and keeps_inside_point:
                state.set_point(f"{zone}_inside", *position)

    @classmethod
    def _observe_chord(
        cls,
        state: JellyState,
        zone: str,
        inside: bool,
        position: tuple[float, float],
        step: tuple[float, float],
    ) -> None:
        """Entry and exit of a straight pass pin the centre to within a few km.

        All zones share one entry point. The first zone entered owns the
        chord until the jellyfish leaves it or changes depth, except that the
        predator zone always takes it over: an accurate predator estimate is
        what keeps jellyfish alive, while feeding and breeding estimates also
        get daily projection updates while the jellyfish holds inside them.
        """
        # The boundary was crossed somewhere during yesterday's drift: use the middle.
        crossing = (position[0] - step[0] / 2, position[1] - step[1] / 2)
        code = CHORD_ZONE_CODES[zone]
        was_inside = state[f"{zone}_was_inside"]
        free = state["chord_zone"] == 0 or zone == "pred"
        if inside and not was_inside and free:
            state.set_point("chord_entry", *crossing)
            state["chord_zone"] = code
        elif not inside and was_inside and state["chord_zone"] == code:
            estimate = state.point(zone) if state[f"{zone}_seen"] else None
            centre = chord_estimate(state.point("chord_entry"), crossing, estimate)
            if centre is not None:
                if zone == "breed":
                    centre = cls._clamp_breed_centre(centre)
                state.set_point(zone, *centre)
                state[f"{zone}_seen"] = 1
            state["chord_zone"] = 0
        state[f"{zone}_was_inside"] = int(inside)

    @staticmethod
    def _clamp_breed_centre(centre: tuple[float, float]) -> tuple[float, float]:
        """The true breeding centre is within one radius of the origin."""
        gap = dist(0.0, 0.0, *centre)
        if gap <= BREED_CENTRE_MAX_OFFSET:
            return centre
        return move_toward((0.0, 0.0), centre, BREED_CENTRE_MAX_OFFSET)

    # ------------------------------------------------------------ decision
    def _decide(
        self, state: JellyState, position: tuple[float, float], s: JellyfishSnapshot
    ) -> tuple[int, bool]:
        """Return (depth, reproduce) for today."""
        if not state.all_headings_known():
            first_unknown = next(d for d in range(4) if not state.heading_known(d))
            return first_unknown, True

        headings = tuple(state.heading(d) for d in range(4))
        currents = [velocity(h, v) for h, v in zip(headings, SPEEDS)]
        predator = state.point("pred") if state["pred_seen"] else None
        day = s.day_of_year

        if s.reproduction_capacity > 0 and day >= FALL_START:
            return self._breeding_season(
                state, position, s, headings, currents, predator
            )

        state["spawn_valid"] = 0
        if state["feed_seen"]:
            anchor = self._feeding_anchor(state, s, headings, predator)
            return self._navigate(
                state, position, anchor, GOAL_FEED, currents, predator
            ), True
        return self._explore(state, position, currents, predator), True

    def _breeding_season(
        self,
        state: JellyState,
        position: tuple[float, float],
        s: JellyfishSnapshot,
        headings: tuple[float, ...],
        currents: list[tuple[float, float]],
        predator: tuple[float, float] | None,
    ) -> tuple[int, bool]:
        """Wait in safety, leave just in time, then spawn at the chosen point."""
        if not state["spawn_valid"]:
            self._choose_spawn_point(state, position, headings, currents, predator)
        spawn = self._sweep(
            state.point("spawn"), headings, s.day_of_year, BREED_MID_DAY
        )
        at_spawn = dist(*position, *spawn) <= ARRIVE_KM

        # Arrived but not actually in the zone: the estimate was off.
        if s.season == Season.WINTER and at_spawn and not s.in_breeding_zone:
            spawn = safe_point(state.point("breed"), predator)
            state.set_point("spawn", *spawn)
            state["leg_a_days"] = state["leg_b_days"] = 0

        if s.season != Season.WINTER and s.day_of_year < self._departure_day(
            state, position, spawn, headings, currents, predator
        ):
            wait_here = (
                self._feeding_anchor(state, s, headings, predator)
                if state["feed_seen"]
                else position
            )
            return self._navigate(
                state, position, wait_here, GOAL_WAIT, currents, predator
            ), True

        # Spend capacity at the chosen spot; after a grace period, anywhere
        # inside the zone, so no capacity is wasted.
        reproduce = at_spawn or s.day_of_year >= WINTER_START + SPAWN_GRACE_DAYS
        depth = self._navigate(state, position, spawn, GOAL_BREED, currents, predator)
        return depth, reproduce

    # ------------------------------------------------------------- targets
    def _feeding_anchor(
        self,
        state: JellyState,
        s: JellyfishSnapshot,
        headings: tuple[float, ...],
        predator: tuple[float, float] | None,
    ) -> tuple[float, float]:
        """Feeding point to hold, or to sweep through if drift is unavoidable."""
        centre = safe_point(state.point("feed"), predator)
        return self._sweep(centre, headings, s.day_of_year, FEED_MID_DAY)

    @staticmethod
    def _sweep(
        point: tuple[float, float],
        headings: tuple[float, ...],
        day: int,
        mid_day: float,
    ) -> tuple[float, float]:
        """Moving target for when no mix of currents can hold still.

        The target drifts with the smallest achievable velocity and passes
        `point` on `mid_day`, so the jellyfish crosses the zone during the
        window it needs it (summer for feeding, early winter for breeding).
        """
        drift_x, drift_y = min_drift(headings)
        if drift_x == 0 and drift_y == 0:
            return point
        ox, oy = drift_x * (day - mid_day), drift_y * (day - mid_day)
        length = (ox * ox + oy * oy) ** 0.5
        if length > MAX_SWEEP_OFFSET:
            ox, oy = ox / length * MAX_SWEEP_OFFSET, oy / length * MAX_SWEEP_OFFSET
        return (point[0] + ox) % OCEAN_SIZE, (point[1] + oy) % OCEAN_SIZE

    def _choose_spawn_point(
        self,
        state: JellyState,
        position: tuple[float, float],
        headings: tuple[float, ...],
        currents: list[tuple[float, float]],
        predator: tuple[float, float] | None,
    ) -> None:
        """Pick the safe breeding spot with the shortest route to feeding."""
        centre_x, centre_y = state.point("breed")
        feed_target = (
            safe_point(state.point("feed"), predator) if state["feed_seen"] else None
        )
        ring = SPAWN_RADIUS_FRACTIONS[state["gene_spawn_radius"]] * ZONE_RADIUS
        rotation = (state["gene_spawn_dir"] - 4) * SPAWN_ROTATION_STEP

        best_point, best_days = None, float("inf")
        for k in range(SPAWN_CANDIDATES):
            angle = radians(k * 360 / SPAWN_CANDIDATES + rotation)
            candidate = (
                (centre_x + cos(angle) * ring) % OCEAN_SIZE,
                (centre_y + sin(angle) * ring) % OCEAN_SIZE,
            )
            if in_no_go(candidate, predator):
                continue
            days = 0.0
            if feed_target is not None:
                route = plan_route(candidate, feed_target, currents, predator)
                days = route[4] if route else float("inf")
            if days < best_days:
                best_point, best_days = candidate, days
        if best_point is None:
            best_point = safe_point((centre_x, centre_y), predator)

        state.set_point("spawn", *best_point)
        state["spawn_valid"] = 1

    @staticmethod
    def _departure_day(
        state: JellyState,
        position: tuple[float, float],
        spawn: tuple[float, float],
        headings: tuple[float, ...],
        currents: list[tuple[float, float]],
        predator: tuple[float, float] | None,
    ) -> int:
        """Latest day to set off and still reach the spawn point as winter starts.

        Recomputed from the current position every day instead of stored.
        With unavoidable drift the target is the upstream sweep point on the
        first day of winter, so the jellyfish drifts across the spawn point.
        """
        arrival = Player2._sweep(spawn, headings, WINTER_START, BREED_MID_DAY)
        route = plan_route(position, arrival, currents, predator)
        travel_days = route[4] if route else 0
        buffer_days = BUFFER_DAYS_PER_STEP * state["gene_buffer"]
        return max(FALL_START, WINTER_START - travel_days - buffer_days)

    def _explore(
        self,
        state: JellyState,
        position: tuple[float, float],
        currents: list[tuple[float, float]],
        predator: tuple[float, float] | None,
    ) -> int:
        """Visit the nearest unvisited lattice waypoint (by travel days).

        Every 200 km disc contains a waypoint of the 4x4 lattice, so the
        tour is guaranteed to find the feeding zone.
        """
        waypoint_count = LATTICE_SIDE * LATTICE_SIDE
        visited = state["explore_visited"]
        for index in range(waypoint_count):
            if dist(*position, *self._waypoint(index)) <= EXPLORE_ARRIVE_KM:
                visited |= 1 << index
        if visited == (1 << waypoint_count) - 1:
            visited = 0  # toured everything without luck: start over
        state["explore_visited"] = visited

        legs_left = state["leg_a_days"] or state["leg_b_days"]
        if state["goal"] == GOAL_EXPLORE and legs_left:
            return self._navigate(
                state, position, position, GOAL_EXPLORE, currents, predator
            )

        best_index, best_days = None, float("inf")
        for index in range(waypoint_count):
            if visited >> index & 1:
                continue
            route = plan_route(position, self._waypoint(index), currents, predator)
            if route is not None and route[4] < best_days:
                best_index, best_days = index, route[4]
        if best_index is None:
            return hold_step(position, position, currents, predator)
        target = self._waypoint(best_index)
        return self._navigate(state, position, target, GOAL_EXPLORE, currents, predator)

    @staticmethod
    def _waypoint(index: int) -> tuple[float, float]:
        """Snake order across the lattice so consecutive waypoints are neighbours."""
        row, col = divmod(index, LATTICE_SIDE)
        if row % 2:
            col = LATTICE_SIDE - 1 - col
        return col * LATTICE_SPACING, row * LATTICE_SPACING

    # ----------------------------------------------------------- movement
    @staticmethod
    def _navigate(
        state: JellyState,
        position: tuple[float, float],
        target: tuple[float, float],
        goal: int,
        currents: list[tuple[float, float]],
        predator: tuple[float, float] | None,
    ) -> int:
        """Follow the stored two-leg route, or plan a new one, or hold."""
        if state["goal"] != goal:
            state["goal"] = goal
            state["leg_a_days"] = state["leg_b_days"] = 0

        if state["leg_a_days"] == 0 and state["leg_b_days"] == 0:
            if dist(*position, *target) <= GREEDY_RANGE_KM:
                return hold_step(position, target, currents, predator)
            route = plan_route(position, target, currents, predator)
            if route is None:
                return hold_step(position, target, currents, predator)
            depth_a, days_a, depth_b, days_b, _ = route
            state["leg_a_depth"], state["leg_a_days"] = depth_a, days_a
            state["leg_b_depth"], state["leg_b_days"] = depth_b, days_b

        if state["leg_a_days"] > 0:
            state["leg_a_days"] = state["leg_a_days"] - 1
            return state["leg_a_depth"]
        state["leg_b_days"] = state["leg_b_days"] - 1
        return state["leg_b_depth"]
