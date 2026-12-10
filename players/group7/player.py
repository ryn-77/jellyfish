"""Group 7 jellyfish.

Each jellyfish dead-reckons its position in its lineage's frame, learns
where the zones are from what it senses, and passes all of it to its
offspring through memory. How much it can remember depends on the memory
size (see grid.memory_plan): compact fields from 5 bytes, exact zone maps
when memory allows, and below 5 bytes it simply reacts to what it senses.

At 16 bytes and above, one-way maps use immediate fall departure.

Modes (derived from memory each day, never stored):
  EXPLORE  founders that have not found food yet: learn the currents, then
           search the ocean.
  ROUTINE  food known: feed all spring and summer, breed in fall and winter.
           Every in/out reading keeps refining the zone centres.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import pairwise
from math import cos, hypot, radians, sin, sqrt

from core.action import Action
from core.depth import Depth
from core.player import Player
from core.seasons import Season
from core.snapshot import JellyfishSnapshot
from players.group7 import grid
from players.group7 import planner as _planner
from players.group7.bits import Layout
from players.group7.four import Four
from players.group7.geometry import RADIUS, Point, delta, dist, shift
from players.group7.memory import State, Zone, load, quantize, store
from players.group7.planner import (
    MAPPED_ROUTE_MARGIN,
    PRED_MARGIN,
    ROUTE_MARGIN,
    all_routes,
    current_model,
    hold,
    hold_target,
    travel,
)
from players.group7.timing import birth_start
from players.group7.tiny import Tiny, seasonal

TOLERANCE_STEPS = 2  # position quantization steps of slack in refine_centers
FIRST_GUESS = 0.5 * RADIUS  # km: a zone's centre is guessed this far past its edge

# Actions are immutable, so one per depth is built once and reused.
ACTIONS = tuple(Action(depth) for depth in Depth)
ZONES = tuple(Zone)


# Up to this size, no compact map layout: 1-3 B hover without a map
# (tiny.py); 4-5 B keep headings and food relative to us (four.py). At 4 B
# that beat hovering (20 random oceans x 16 settings: wins 168 to 110, mean
# population 1426 -> 1748, alive 68% -> 82%) and our 4 B map layout; at 5 B,
# with a home byte, it beat the 5 B map layout (wins 152 to 120, alive
# 61% -> 82%, mean rank against the class 3.62 -> 3.56).
TINY_MAX = 5
FOUR_BYTES = 4
CONE = 25.0  # degrees: currents all within this cone -> seasonal fallback
RAND_SWITCH = 12.0  # search: mean days riding one current before switching
# Predator handling (together, over 368 configs at 8 and 32 B, J 5/10, all
# S, random and class maps: wins 116 to 93, alive 89% -> 92%, founders eaten
# in the first half-year 20% -> 15%):
LOOK_DAYS = 8  # search: days ahead to check a ride against the predator
ESCAPE_SWING = radians(40.0)  # escape: how far off the predator estimate may be
# Inherited risk gene (only where a byte is spare): how many travel days one
# day in the predator zone is worth. Founders draw one at random, the young
# inherit it and sometimes mutate, so lineages whose risk level suits the
# ocean spread.
GENES = True
GENE_MUTATION = 0.1  # chance a newborn redraws its gene
RISK_WEIGHTS = (10.0, 30.0, 60.0, 120.0)
GENE_SET = 0x80


WAIT_TO_SPAWN = tuple(Action(depth, reproduce=False) for depth in Depth)
# All candidate sites lie well inside a 200-km breeding zone.
SPAWN_OFFSETS = (
    (0, 0),
    (90, 0),
    (65, 65),
    (0, 90),
    (-65, 65),
    (-90, 0),
    (-65, -65),
    (0, -90),
    (65, -65),
)


def coarse(displacement: Point) -> Point:
    """Round a relative displacement to 25 km for reusable route calculations."""
    return (round(displacement[0] / 25) * 25, round(displacement[1] / 25) * 25)


@lru_cache(maxsize=4096)
def travel_days(model, displacement: Point) -> float:
    if displacement == (0, 0):
        return 0.0
    return min((route[0] for route in all_routes(displacement, model)), default=360.0)


@lru_cache(maxsize=2048)
def spawn_offset(model, food: Point, predator: Point | None) -> Point:
    """Choose a safe interior birthplace with a short current-assisted trip to food.

    Inputs are reconstructed from this jellyfish's memory. Only the result of
    the same geometric calculation is reused across identical inputs.
    """

    def score(offset):
        # Where a predator overlaps breeding, prefer sites clear of its margin.
        shortfall = 0.0
        if predator is not None:
            shortfall = max(0.0, RADIUS + PRED_MARGIN - dist(offset, predator))
        days = travel_days(model, coarse(delta(offset, food)))
        return shortfall, days + 0.02 * hypot(*offset)

    return min(SPAWN_OFFSETS, key=score)


@lru_cache(maxsize=256)
def collinear(headings: tuple[int, ...], bits: int) -> bool:
    """All four currents within a CONE-degree cone: there is no second
    dimension to steer in, so maps and routes are of no use."""
    circle = 1 << bits
    ordered = sorted(headings)
    gaps = [b - a for a, b in pairwise(ordered)]
    gaps.append(circle + ordered[0] - ordered[-1])
    return max(gaps) * 360 >= (360 - CONE) * circle


@lru_cache(maxsize=256)
def can_hold_position(headings: tuple[int, ...], bits: int) -> bool:
    """A mix of positive-speed currents can cancel if no angular gap exceeds 180 degrees."""
    circle = 1 << bits
    ordered = sorted(headings)
    gaps = [b - a for a, b in pairwise(ordered)]
    gaps.append(circle + ordered[0] - ordered[-1])
    return 2 * max(gaps) <= circle


def project(center: Point, pos: Point, inside: bool, tol: float) -> Point | None:
    """Closest point to `center` that agrees with an in/out reading at pos,
    or None if it already agrees."""
    d = dist(center, pos)
    if inside and d > RADIUS + tol:
        target = RADIUS + tol
    elif not inside and d < RADIUS - tol:
        target = RADIUS - tol
    else:
        return None
    if d < 1e-6:
        return None
    return shift(pos, delta(pos, center), target / d)


def ahead(pos: Point, vel, km: float) -> Point:
    """The point km further along our direction of travel."""
    speed = hypot(*vel)
    return shift(pos, vel, km / speed) if speed > 1e-9 else pos


def _exit_days(rel: Point, v) -> float:
    """Days t until |rel + t v| = R (+margin), i.e. until we leave the disc."""
    vx, vy = v
    a = vx * vx + vy * vy
    b = 2 * (rel[0] * vx + rel[1] * vy)
    c = rel[0] ** 2 + rel[1] ** 2 - (RADIUS + PRED_MARGIN) ** 2
    disc = b * b - 4 * a * c
    days = (-b + sqrt(max(disc, 0.0))) / (2 * a) if a > 1e-12 else float("inf")
    return days if days > 0 else float("inf")


def escape(pos: Point, pred: Point, model) -> int:
    """Depth that carries us out of the predator zone soonest: either back
    out, or straight through if no current points away from its centre.

    The centre estimate is often tens of degrees off, so score each current
    against the estimate and against copies of it swung ESCAPE_SWING either
    way around the nearest rim point (after Group 5), and take the current
    whose worst case is shortest. Backing out the way we came does well
    under all three."""
    rel = delta(pred, pos)  # our position relative to the predator centre
    if ESCAPE_SWING:
        d = hypot(*rel)
        if d > 1e-6:
            ux, uy = rel[0] / d, rel[1] / d  # from the centre towards us
            d = min(d, RADIUS - 10.0)
            rim = (ux * RADIUS, uy * RADIUS)  # nearest rim point, centre-relative
            rels = []
            for ang in (0.0, ESCAPE_SWING, -ESCAPE_SWING):
                ca, sa = cos(ang), sin(ang)
                # centre swung around the rim point; our offset from it
                cx = rim[0] - (rim[0] * ca - rim[1] * sa)
                cy = rim[1] - (rim[0] * sa + rim[1] * ca)
                rels.append((ux * d - cx, uy * d - cy))
            best, best_days = 0, float("inf")
            for depth, v in enumerate(model.vels):
                days = max(_exit_days(r, v) for r in rels)
                if days < best_days:
                    best, best_days = depth, days
            return best
    best, best_days = 0, float("inf")
    for depth, v in enumerate(model.vels):
        days = _exit_days(rel, v)
        if days < best_days:
            best, best_days = depth, days
    return best  # no exit found (estimate off): surface, the fastest way through


def search_pair(vels) -> tuple[int, int]:
    """SURFACE and the fastest current that crosses it at a decent angle
    (|sin| >= 0.5); SHALLOW if none does."""
    v0 = vels[0]
    for k in (1, 2, 3):
        vk = vels[k]
        cross = v0[0] * vk[1] - v0[1] * vk[0]
        if abs(cross) >= 0.5 * hypot(*v0) * hypot(*vk):
            return (0, k)
    return (0, 1)


class Player7(Player):
    def __init__(self, memory_size, lifetime_days, rng):
        super().__init__(memory_size, lifetime_days, rng)
        plan = grid.memory_plan(memory_size)
        if GENES and memory_size >= 16:
            # Keep the last byte for the gene: it beat the richer layout at
            # 64 B (20 oceans, mean 1399 -> 1446) and is free elsewhere.
            plan = grid.memory_plan(memory_size - 1)
        if memory_size <= TINY_MAX:
            plan = (None, None)
        self.layout: Layout | None = plan[0]
        self.grid: grid.GridConfig | None = plan[1]
        self.mapped = tuple(ZONES[z] for z in self.grid.zones) if self.grid else ()
        self.margin = MAPPED_ROUTE_MARGIN if Zone.PRED in self.mapped else ROUTE_MARGIN
        small = Four if memory_size >= FOUR_BYTES else Tiny
        self.tiny = small(memory_size, rng) if self.layout is None else None
        used = 0
        if self.layout:
            used = self.layout.total_bytes
            if self.grid:
                used = max(used, self.grid.offset) + self.grid.nbytes * len(
                    self.grid.zones
                )
        self.gene_at = (
            memory_size - 1 if GENES and self.layout and memory_size > used else None
        )
        if self.layout:
            # Slack for our own position error when checking in/out readings.
            self.tol = TOLERANCE_STEPS * 1000.0 / (1 << self.layout.pos_bits) + 5.0

    # ================================================================ turn
    def act(self, snapshot: JellyfishSnapshot) -> Action:
        action = self.act_inner(snapshot)
        s = snapshot
        if (
            action.reproduce
            and s.season == Season.WINTER
            and s.reproduction_capacity > 0
            and s.day_of_year
            < birth_start(
                s.day_of_year, s.age_days, self.lifetime_days, s.reproduction_capacity
            )
        ):
            # Too early: babies born now would die before their own winter's
            # births are done. Stay put and give birth later.
            return WAIT_TO_SPAWN[action.depth]
        return action

    def act_inner(self, snapshot: JellyfishSnapshot) -> Action:
        s = snapshot
        if self.layout is None:
            return self.tiny.act(s)

        self.depth_now = int(s.depth)
        st = load(s.memory, self.layout)
        founder = s.birth_year == 1 and s.birth_day_of_year == 1
        age = s.age_days

        if self.gene_at is not None:
            _planner.PRED_WEIGHT = RISK_WEIGHTS[self.risk_gene(s, founder, age)]

        if founder and age == 0:
            # Unused by the random search, but it keeps the random stream (and
            # so the benchmark results) unchanged.
            st.feed_b = self.rng.randrange(4)

        # Dead reckoning: we drifted yesterday with the current we feel now.
        # Founders on day 1 and newborns on their first turn have not moved.
        moved = not (age == 0 or (age == 1 and not founder))
        if moved:
            st.x = (st.x + s.velocity[0]) % 1000.0
            st.y = (st.y + s.velocity[1]) % 1000.0
        st.headings[int(s.depth)] = quantize(s.heading, 360.0, self.layout.heading_bits)

        if not st.feed_known and s.in_feeding_zone:
            st.feed_known = True  # found food: guess its centre lies ahead
            st.set_center(Zone.FEED, ahead(st.pos, s.velocity, FIRST_GUESS))
        if s.in_predator_zone and st.pred_center() is None:
            st.set_pred(ahead(st.pos, s.velocity, FIRST_GUESS))
        mapped = self.update_grids(st, s)
        self.refine_centers(st, s, skip=mapped)

        if founder and age < 3:
            action = ACTIONS[age + 1]  # sample each depth once
        else:
            action = self.decide(st, s)
        store(st, s.memory, self.rng)
        return action

    def risk_gene(self, s: JellyfishSnapshot, founder: bool, age: int) -> int:
        """Read (and at birth set or mutate) the inherited risk gene."""
        mem, i = s.memory, self.gene_at
        if (
            founder
            and age == 0
            or age == 1
            and not founder
            and self.rng.random() < GENE_MUTATION
        ):
            mem[i] = GENE_SET | self.rng.randrange(len(RISK_WEIGHTS))
        if not mem[i] & GENE_SET:
            return 1  # unset: the default weight
        return mem[i] & 3

    @staticmethod
    def goal(s: JellyfishSnapshot) -> Zone:
        if s.season in (Season.FALL, Season.WINTER) and s.reproduction_capacity > 0:
            return Zone.BREED
        return Zone.FEED

    # ======================================================= zone learning
    def update_grids(self, st: State, s: JellyfishSnapshot) -> tuple[Zone, ...]:
        """Feed today's readings to the candidate grids (if memory has room)
        and copy their estimates into the centre fields. Returns the zones
        the grids now take care of."""
        cfg = self.grid
        if cfg is None:
            return ()
        readings = (s.in_feeding_zone, s.in_breeding_zone, s.in_predator_zone)
        pos = st.pos
        for zone in self.mapped:
            if not grid.observe(s.memory, cfg, zone, pos, readings[zone]):
                continue
            if zone == Zone.FEED:
                seen = st.feed_known
            elif zone == Zone.PRED:
                seen = st.pred_center() is not None
            else:
                seen = True
            center = grid.estimate(s.memory, cfg, zone) if seen else None
            if center is not None and zone == Zone.PRED:
                st.set_pred(center)
            elif center is not None:
                st.set_center(zone, center)
        return self.mapped

    def refine_centers(self, st: State, s: JellyfishSnapshot, skip=()) -> None:
        """Nudge each centre estimate to agree with today's in/out reading.

        Inside a zone means its centre is within RADIUS of us; outside means
        it is farther. When the estimate breaks that, project it back onto the
        boundary (with a tolerance for our own position error). This needs no
        extra memory and keeps every estimate honest, the predator's included.
        """
        if len(skip) == 3:
            return  # the maps take care of every zone
        tol = self.tol
        pred = st.pred_center() if Zone.PRED not in skip else None
        if pred is not None:
            fixed = project(pred, st.pos, s.in_predator_zone, tol)
            if fixed is not None:
                st.set_pred(fixed)
        # Breeding last: on small layouts it moves the whole frame.
        for zone, inside in (
            (Zone.FEED, s.in_feeding_zone),
            (Zone.BREED, s.in_breeding_zone),
        ):
            if zone in skip or (zone == Zone.FEED and not st.feed_known):
                continue
            fixed = project(st.center(zone), st.pos, inside, tol)
            if fixed is not None:
                self.set_center(st, s, zone, fixed)

    def set_center(self, st: State, s: JellyfishSnapshot, zone: Zone, p: Point) -> None:
        """Store a centre; if that moved the frame, move the maps with it."""
        step = self.grid.cell if self.grid else 0.0
        moved = st.set_center(zone, p, step)
        if moved is not None and self.grid is not None:
            kx, ky = round(moved[0] / step), round(moved[1] / step)
            grid.shift_frame(s.memory, self.grid, kx, ky)

    # ============================================================ decisions
    def decide(self, st: State, s: JellyfishSnapshot) -> Action:
        headings = tuple(st.headings)
        if CONE and collinear(headings, self.layout.heading_bits):
            return seasonal(s)
        model = current_model(headings, self.layout.heading_bits)
        day = (s.year - 1) * 360 + s.day_of_year - 1
        pos = st.pos
        pred = st.pred_center()
        if s.in_predator_zone and pred is not None and dist(pos, pred) > RADIUS:
            # We are inside, so the centre is within RADIUS: pull it closer.
            pred = shift(pos, delta(pos, pred), 0.5 * RADIUS / dist(pos, pred))
            st.set_pred(pred)
        if self.memory_size >= 16 and not can_hold_position(
            headings, self.layout.heading_bits
        ):
            return self.one_way_action(st, s, model, day, pos, pred)
        zone = self.goal(s)
        inside = s.in_feeding_zone if zone == Zone.FEED else s.in_breeding_zone

        busy = inside and (
            s.season == Season.SUMMER
            if zone == Zone.FEED
            else s.season == Season.WINTER
        )
        if s.in_predator_zone and pred is not None and not busy:
            return ACTIONS[escape(pos, pred, model)]
        # Without a predator map, at least get through it quickly.
        hurry = s.in_predator_zone and not busy

        if not st.feed_known:
            return ACTIONS[self.explore(st, model, day, pred, hurry)]

        # Days until the zone is needed: feeding opens on day 91, births on
        # day 271. Where currents never cancel, this lets us wait upstream
        # instead of drifting through the zone before it is any use.
        # `need` is how long we must then stay: the rest of summer, or a day
        # per offspring (plus slack) in winter.
        doy = s.day_of_year
        if zone == Zone.BREED:
            start = birth_start(
                doy, s.age_days, self.lifetime_days, s.reproduction_capacity
            )
            lead = max(0, start - doy)
            need = s.reproduction_capacity + 5
        elif s.season == Season.SUMMER:
            lead, need = 0, 181 - doy
        else:
            lead, need = (91 - doy) % 360, 90
        target = hold_target(st.center(zone), pred)
        return ACTIONS[
            hold(pos, target, model, day, pred, lead, hurry, need, self.margin)
        ]

    def one_way_action(self, st, s, model, day, pos, pred) -> Action:
        """Use a safe birthplace with a short onward trip to food on one-way maps."""
        if s.in_predator_zone:
            return ACTIONS[escape(pos, pred, model)] if pred is not None else ACTIONS[0]

        if not st.feed_known:
            return ACTIONS[self.explore(st, model, day, pred, False)]

        doy = s.day_of_year
        food = hold_target(st.center(Zone.FEED), pred)
        if self.goal(s) == Zone.BREED:
            center = st.center(Zone.BREED)
            relative_pred = coarse(delta(center, pred)) if pred is not None else None
            offset = spawn_offset(model, coarse(delta(center, food)), relative_pred)
            spawn = shift(center, offset)
            # Waiting in fall spends time drifting. Start the breeding trip now.
            depth = travel(pos, spawn, model, day, pred, False, self.margin)
            # In the first four winter days allow a short approach to the
            # preferred birthplace; then spend capacity anywhere legal.
            if (
                s.season == Season.WINTER
                and s.in_breeding_zone
                and doy < 275
                and dist(pos, spawn) > 100
                and s.age_days + 5 < self.lifetime_days
            ):
                return WAIT_TO_SPAWN[depth]
            return ACTIONS[depth]
        if s.season == Season.SUMMER:
            lead, need = 0, 181 - doy
        else:
            lead, need = (91 - doy) % 360, 90
        depth = hold(pos, food, model, day, pred, lead, False, need, self.margin)
        return ACTIONS[depth]

    def explore(self, st: State, model, day: int, pred, hurry: bool) -> int:
        """Search for the feeding zone. Random long rides on two fast
        currents beat sweeping a fixed lattice of waypoints (year-1 young
        over 60 oceans: 32 vs 25) and fan the founders out."""
        return self.rand_search(model, pred, st.pos)

    def rand_search(self, model, pred, pos) -> int:
        """Ride one of two fast currents, switching now and then (about
        every RAND_SWITCH days): long straight runs cover new water fast,
        and the randomness fans founders out. The two must not be parallel,
        or we would only ever search one line of the ocean."""
        pair = search_pair(model.vels)
        depth = (
            self.depth_now if self.depth_now in pair else pair[self.rng.randrange(2)]
        )
        if self.rng.random() < 1.0 / RAND_SWITCH:
            depth = pair[depth == pair[0]]
        if pred is not None:
            # Look several days ahead: a straight ride wraps around the ocean
            # and comes back through the same predator zone, and one day of
            # warning is too late to steer around it. Keep the chosen current
            # if it stays clear, else the other one, else whichever current
            # (fastest first) does.
            r = RADIUS + self.margin
            other = pair[depth == pair[0]]
            order = (depth, other) + tuple(d for d in range(4) if d not in pair)
            exposure = [
                sum(
                    dist((pos[0] + vx * t, pos[1] + vy * t), pred) <= r
                    for t in range(1, LOOK_DAYS + 1)
                )
                for vx, vy in (model.vels[d] for d in order)
            ]
            depth = order[min(range(len(order)), key=lambda i: (exposure[i], i))]
        return depth

    # ================================================= too little memory
    @staticmethod
    def reactive(s: JellyfishSnapshot) -> Action:
        """Under 5 bytes there is no room for a map: react to what we sense."""
        if s.in_predator_zone:
            return Action(Depth.SURFACE)  # cross it as fast as possible
        breed = s.season in (Season.FALL, Season.WINTER) and s.reproduction_capacity > 0
        if s.in_breeding_zone if breed else s.in_feeding_zone:
            return Action(Depth.DEEP)  # linger where we need to be
        return Action(Depth((s.day_of_year // 30) % 4))  # roam: vary the current
