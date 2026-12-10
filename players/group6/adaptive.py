"""Small-memory strategy for Player 6 (1-7 bytes).

Strategies by memory size, in order:
    1-3 bytes   genome mode: evolved route depths, selection does the search
    4-5 bytes   vector mode, drop-breeding: feeding vector + precise headings
    6-7 bytes   vector mode: feeding and breeding vectors + headings

One memory layout grows with every byte. The layout depends only on the
memory size, so it is computed once per player; every jellyfish's own
state lives in its memory.

Memory is a little-endian bit field (the "header"), followed, when it fits,
by a byte-aligned grid of 1-bit cells ("predator sensed here").

Hint mode (1-2 bytes), byte 0:
    bits 0-1 feeding hint, 2-3 breeding hint, 4-5 exit hint,
    bit 6 was in target yesterday, bit 7 feeding hint known
    byte 1 (2 bytes only): heading of each depth's current, 2 bits each

Vector mode (3+ bytes), in order:
    leftover x (r), leftover y (r), flags (feed found [, predator known]
    [, inside predator pass]), vectors of 2 x v bits each (feeding,
    breeding [, predator] [, predator entry point] [, grid origin]),
    headings 4 x h, gene g
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, floor, hypot, isqrt, radians, sin, sqrt

from core.depth import Depth
from core.seasons import Season
from core.snapshot import JellyfishSnapshot

_WORLD = 1000.0
_RADIUS = 200.0
_DEPTHS = tuple(Depth)
_SPEEDS = tuple(depth.speed for depth in _DEPTHS)
_SLOW_FIRST = tuple(sorted(_DEPTHS, key=lambda d: d.speed))
_FEEDING, _BREEDING, _PREDATOR, _EDGE = range(4)

# bytes -> (vector bits, leftover bits, heading bits, predator vector,
#           breeding offset bits per axis; 0 = same as vector bits)
_TABLE = {
    3: (5, 1, 0, False, 0),
    4: (7, 1, 0, False, 0),  # rel offset REVERTED Dec 6: lost -0.77, h=1 too coarse
    5: (8, 3, 2, False, 4),  # rel offset Dec 6: breeding 4 bits, h=2, torus
    6: (8, 3, 2, False, 0),
    7: (9, 3, 3, False, 0),
    8: (6, 3, 5, True, 0),  # predator vector beats precision (fix 1)
    9: (7, 2, 6, True, 0),
    10: (8, 3, 6, True, 0),
    11: (9, 4, 6, True, 0),
    12: (10, 3, 7, True, 0),
}
_PLANNER_HEADING_BITS = 5
_MIN_GRID_CELLS = 16  # 4 x 4 cells of 250 km
_MAX_GENE = 8
_TIME_CELL_KM = 2.0  # travel times are cached on a grid this fine
_RING = tuple((cos(radians(a)), sin(radians(a))) for a in range(0, 360, 30))
_UNREACHABLE_DAYS = 10_000.0


@dataclass(frozen=True)
class Layout:
    memory: int
    hints: bool = False
    v: int = 0
    r: int = 0
    h: int = 0
    predator: bool = False
    edge: bool = False
    d: int = 0  # breeding offset bits per axis (0 = same as v)
    single: bool = False  # Idea A Dec 6: only the feeding vector, no breeding slot
    grid_x: int = 0  # grid columns (0 = no grid)
    grid_y: int = 0
    gene: int = 0  # bits for the caution gene
    gene2: int = 0  # bits for the restlessness gene

    @property
    def vectors(self) -> int:
        if self.single:
            return 1
        return 2 + self.predator + self.edge

    @property
    def breed_bits(self) -> int:
        """Bits per axis for the breeding slot (offset from feeding)."""
        if self.single:
            return 0
        return self.d if self.d else self.v

    @property
    def flags(self) -> int:
        return 1 + self.predator + self.edge

    @property
    def header_bits(self) -> int:
        if self.hints:
            return 8 + 4 * self.h
        return (
            2 * self.r
            + self.flags
            + 2 * self.v
            + 2 * self.breed_bits
            + 2 * self.v * self.predator
            + 2 * self.v * self.edge
            + 4 * self.h
            + self.gene
            + self.gene2
        )

    @property
    def header_bytes(self) -> int:
        return (self.header_bits + 7) // 8


def _bits(v, r, h, predator, edge, d: int = 0, single: bool = False) -> int:
    breed = 0 if single else (d if d else v)
    return (
        2 * r
        + 1
        + predator
        + edge
        + 2 * v
        + 2 * breed
        + 2 * v * predator
        + 2 * v * edge
        + 4 * h
    )


def _genes(slack: int) -> tuple[int, int]:
    first = min(_MAX_GENE, slack)
    return first, min(_MAX_GENE, slack - first)


def make_layout(memory: int, single: bool = False) -> Layout:
    """The layout for a memory size. Every byte adds or widens something."""
    total = 8 * memory
    if memory <= 2:
        return Layout(memory, hints=True, h=2 if memory == 2 else 0)
    if single and memory == 4:
        # Idea A Dec 6: only the feeding vector; freed bits buy h=3 headings.
        v, r, h, predator, d = 7, 1, 3, False, 0
        gene, gene2 = _genes(total - _bits(v, r, h, predator, False, d, True))
        return Layout(
            memory,
            v=v,
            r=r,
            h=h,
            predator=predator,
            d=d,
            single=True,
            gene=gene,
            gene2=gene2,
        )
    if single and memory == 3:
        # Idea A Dec 6 at 3 B: only the feeding vector; freed bits buy h=2 headings.
        v, r, h, predator, d = 5, 1, 2, False, 0
        gene, gene2 = _genes(total - _bits(v, r, h, predator, False, d, True))
        return Layout(
            memory,
            v=v,
            r=r,
            h=h,
            predator=predator,
            d=d,
            single=True,
            gene=gene,
            gene2=gene2,
        )
    if single and memory == 5:
        # Fix 1 Dec 7: 5 B drop-breeding test. Only the feeding vector;
        # freed bits buy h=3 headings. The relative-offset breeding layout
        # converts food to births badly (10.9 births per 1000 eat-days).
        v, r, h, predator, d = 8, 3, 3, False, 0
        gene, gene2 = _genes(total - _bits(v, r, h, predator, False, d, True))
        return Layout(
            memory,
            v=v,
            r=r,
            h=h,
            predator=predator,
            d=d,
            single=True,
            gene=gene,
            gene2=gene2,
        )
    if memory in _TABLE:
        v, r, h, predator, d = _TABLE[memory]
        gene, gene2 = _genes(total - _bits(v, r, h, predator, False, d))
        return Layout(
            memory, v=v, r=r, h=h, predator=predator, d=d, gene=gene, gene2=gene2
        )

    v, r, h, edge = 10, 3, 7, False
    while True:
        if h < 8 and _bits(v, r, h + 1, True, edge) <= total:
            h += 1
        elif r < 4 and _bits(v, r + 1, h, True, edge) <= total:
            r += 1
        elif v < 12 and _bits(v + 1, r, h, True, edge) <= total:
            v += 1
        elif not edge and _bits(v, r, h, True, True) <= total:
            edge = True
        else:
            break

    # The grid takes every whole byte after the header; the header's last
    # partial byte goes to the genes.
    used = _bits(v, r, h, True, edge)
    start = (used + 7) // 8
    cells = 8 * (memory - start)
    grid_x = grid_y = 0
    if cells >= _MIN_GRID_CELLS:
        grid_y = isqrt(cells)
        grid_x = cells // grid_y
        room = 8 * start
    else:
        room = total
    gene, gene2 = _genes(room - used)
    return Layout(
        memory,
        v=v,
        r=r,
        h=h,
        predator=True,
        edge=edge,
        grid_x=grid_x,
        grid_y=grid_y,
        gene=gene,
        gene2=gene2,
    )


class AdaptiveBrain:
    """Decides a depth from a memory laid out by `make_layout`."""

    hint_explore_chance = 0.03  # per day, leave a hinted depth to explore
    gene_mutation_chance = 0.25
    grid_penalty = 1.5  # in units of the predator penalty
    hold_radius_km = 60.0  # 3-7 B: inside the target, keep a current this close
    min_progress = 0.3  # 3-7 B: keep a current if this share of it helps
    explore_scale = 1.0  # multiplies explore_switch_chance
    route_check = True  # travelling: detour round a predator zone on the route
    g4_style = True  # 1 B: deep inside, surface in predator, fast-only search
    g4_capacity = True  # 1-2 B: target breeding only with capacity left
    g4_breed_known = True  # 1-2 B: spend a bit on "breeding current known"
    torus_travel = True  # 3-7 B with headings: choose rides that wrap around (confirmed Dec 6: +0.68 avg at 6 B, +0.46 at 7 B over 60 fresh seeds, 2 of 3 blocks significant)
    drop_breeding = True  # 4 B Idea A Dec 6 CONFIRMED: no breeding vector; freed bits buy h=3 headings + torus (+1.56 avg over 40 fresh seeds, 31 better / 4 worse / 5 tied)
    drop_breeding_3b = True  # 3 B Idea A Dec 6 CONFIRMED: no breeding vector; freed bits buy h=2 headings + torus (+1.35 avg over 40 fresh seeds, 27 better / 8 worse / 5 tied)
    drop_breeding_5b = True  # 5 B Fix 1 Dec 7 TESTING: drop breeding, h=3 headings; relative-offset converts food to births badly (10.9 per 1000 eat-days)
    stagger_salt = True  # 1-2 B: fan the population out on day 1 (Group 3 idea)
    ride_day_cost = 2.0  # km per day ridden
    ride_hysteresis_km = 10.0
    g4_max_bytes = 2  # use the 1-byte g4 rules up to this size
    g4_two = 2  # 2 B: 1 = fast search only, 2 = full 1-byte g4 rules
    genome_mode = True  # 1-2 B: evolved route genome instead of hints
    genome_mode_3b = True  # Dec 7: genome mode at 3 B; vector layout collapses on named maps (confirmed +4.15 / +4.29)
    search_switch = 1 / 12  # _fast_search: probability of switching currents each day
    surface_escape = True  # 3-7 B: surface in the predator zone (target known)
    fast_explore = True  # 3-7 B, target unknown: surface in predator, fast search
    route_margin_km = 40.0  # how far outside the predator zone the detour goes
    # Planner knobs (formerly inherited from the compact strategy).
    wrap_routes = True  # consider routes that wrap around the ocean's edge
    predator_extra_km = 0.0  # treat the predator zone as this much wider
    predator_margin_km = 40.0
    predator_penalty_days = 8.0
    predator_penalty_km = 300.0
    pass_day = (135.5, 305.0)  # drifting pass crosses centre: summer, winter
    min_drift_km = 0.3
    ride_tolerance_km = 50.0
    explore_switch_chance = (1 / 12, 1 / 8, 1 / 4, 1 / 2)  # by depth, fast first

    def __init__(self, rng, memory_size: int) -> None:
        self.rng = rng
        self._velocities: dict[int, tuple] = {}
        self._drifts: dict[int, tuple[float, float]] = {}
        self._near: dict[int, dict] = {}
        self._pairs: dict[tuple, list] = {}
        self._times: dict[tuple, dict] = {}
        single = (
            (self.drop_breeding and memory_size == 4)
            or (self.drop_breeding_3b and memory_size == 3)
            or (self.drop_breeding_5b and memory_size == 5)
        )
        layout = self.layout = make_layout(memory_size, single=single)
        self._planner = layout.h >= _PLANNER_HEADING_BITS and not layout.hints
        if layout.hints:
            return
        v, r = layout.v, layout.r
        d = layout.breed_bits
        self._fine_bits = v + r
        self._fine_mask = (1 << self._fine_bits) - 1
        self._fine_per_km = (1 << self._fine_bits) / _WORLD
        self._v_mask = (1 << v) - 1
        self._r_mask = (1 << r) - 1
        # Breeding slot (offset from feeding): d bits per axis, after feeding.
        self._d_mask = (1 << d) - 1
        self._fine_bits_d = d + r
        self._fine_mask_d = (1 << self._fine_bits_d) - 1
        self._fine_per_km_d = (1 << self._fine_bits_d) / _WORLD
        self._flag_at = 2 * r
        self._vec_at = 2 * r + layout.flags
        self._breed_at = self._vec_at + 2 * v
        self._head_at = (
            self._vec_at + 2 * v + 2 * d + 2 * v * layout.predator + 2 * v * layout.edge
        )
        self._gene_at = self._head_at + 4 * layout.h
        self._gene2_at = self._gene_at + layout.gene
        names = [_FEEDING] if layout.single else [_FEEDING, _BREEDING]
        names += [_PREDATOR] * layout.predator + [_EDGE] * layout.edge
        self._slot = {name: i for i, name in enumerate(names)}
        flagged = [_FEEDING] + [_PREDATOR] * layout.predator + [_EDGE] * layout.edge
        self._known_flag = {name: 1 << i for i, name in enumerate(flagged)}
        # Bit position and mask for each of the 2*count vector components.
        # Feeding uses v bits; breeding uses d bits; predator/edge use v bits.
        dmask = (1 << d) - 1
        pos, masks = [], []
        pos += [self._vec_at, self._vec_at + v]
        masks += [self._v_mask, self._v_mask]
        nxt = self._vec_at + 2 * v
        if not layout.single:
            pos += [self._breed_at, self._breed_at + d]
            masks += [dmask, dmask]
            nxt = self._breed_at + 2 * d
        for _ in range(layout.predator + layout.edge):
            pos += [nxt, nxt + v]
            masks += [self._v_mask, self._v_mask]
            nxt += 2 * v
        self._vec_pos = pos
        self._vec_mask = masks

    # ------------------------------------------------------------- headings
    def _velocity_table(self, headings: int):
        table = self._velocities.get(headings)
        if table is None:
            h = self.layout.h
            mask, codes = (1 << h) - 1, 1 << h
            entries = []
            for index in range(4):
                angle = radians(((headings >> (h * index)) & mask) * 360 / codes)
                speed = _SPEEDS[index]
                entries.append((speed * sin(angle), -speed * cos(angle)))
            table = self._velocities[headings] = tuple(entries)
        return table

    @staticmethod
    def _sampling(s: JellyfishSnapshot) -> Depth | None:
        """Founders ride each current once in their first days."""
        if s.birth_year == 1 and s.birth_day_of_year == 1 and s.age_days < 3:
            return _DEPTHS[s.age_days + 1]
        return None

    # ---------------------------------------------------------------- genes
    @staticmethod
    def _signed(value: int, width: int) -> int:
        return value - (1 << width) if width and value >> (width - 1) else value

    # ------------------------------------------------------------- genome mode
    # 1-2 B evolved route genome (our own take on the evolutionary idea).
    # Byte 0 holds two depths per route: feeding in bits 0-3, breeding in
    # bits 4-7. Each day the jellyfish mixes its two route depths 50/50,
    # which drifts it along the average of two currents. Founders draw a
    # random genome; newborns mutate one slot with a small chance, so good
    # routes spread through the population and bad ones die out. At 2 B,
    # byte 1 counts days since the target was last seen; a route that fails
    # for 120 days is replaced with a random one.
    genome_mutation = 0.05  # per-slot mutation chance on birth
    genome_patience = 120  # days without the target before a route is replaced
    genome_fast_founders = True  # founders draw fast currents only, no DEEP

    def _genome_depth(self, s: JellyfishSnapshot) -> Depth:
        m = s.memory
        founder = s.birth_year == 1 and s.birth_day_of_year == 1 and s.age_days == 0
        newborn = s.age_days == 1 and not founder
        if founder:
            # Founders draw fast currents only: DEEP (5 km/day) is too slow
            # for searching, so it is left out of the starting gene pool.
            # Newborn mutation can still reintroduce it.
            if self.genome_fast_founders:
                m[0] = 0
                for start in range(0, 8, 2):
                    m[0] |= self.rng.randrange(3) << start
            else:
                m[0] = self.rng.getrandbits(8)
        elif newborn:
            for start in range(0, 8, 2):
                if self.rng.random() < self.genome_mutation:
                    m[0] ^= self.rng.randrange(1, 4) << start
        to_breed = s.season in (Season.FALL, Season.WINTER) and (
            s.reproduction_capacity > 0
        )
        arrived = s.in_breeding_zone if to_breed else s.in_feeding_zone
        if len(m) > 1:
            m[1] = 0 if arrived else min(255, m[1] + 1)
            if m[1] >= self.genome_patience:
                shift = 4 if to_breed else 0
                m[0] &= ~(0x0F << shift) & 0xFF
                m[0] |= self.rng.getrandbits(4) << shift
                m[1] = 0
        if s.in_predator_zone:
            return Depth.SURFACE
        if arrived:
            return Depth.DEEP
        route = m[0] >> (4 if to_breed else 0)
        pick = route & 3 if self.rng.random() < 0.5 else (route >> 2) & 3
        return _DEPTHS[pick]

    def _mutate(self, value: int, width: int) -> int:
        if not width or self.rng.random() >= self.gene_mutation_chance:
            return value
        step = max(1, (1 << width) >> 4)
        limit = 1 << (width - 1)
        signed = self._signed(value, width) + (
            step if self.rng.random() < 0.5 else -step
        )
        return max(-limit, min(limit - 1, signed)) & ((1 << width) - 1)

    def _factor(self, value: int, width: int) -> float:
        """A gene as a factor between 0.5 and 1.5 (1.0 for zeroed memory)."""
        return 1.0 + self._signed(value, width) / (1 << width) if width else 1.0

    # -------------------------------------------------------------- decide
    def choose_depth(self, s: JellyfishSnapshot) -> Depth:
        if self.genome_mode and (
            self.layout.memory <= 2 or (self.genome_mode_3b and self.layout.memory == 3)
        ):
            return self._genome_depth(s)
        if self.layout.hints:
            return self._hint_depth(s)
        if self.g4_style and self.layout.memory <= self.g4_max_bytes:
            return self._hint_g4(s)
        return self._vector_depth(s)

    # ----------------------------------------------------------- hint mode
    def _target_zone(self, s: JellyfishSnapshot) -> int:
        if s.season in (Season.SPRING, Season.SUMMER):
            return _FEEDING
        return _BREEDING

    def _fast_search(self, s: JellyfishSnapshot) -> Depth:
        """Search on fast currents only, switching now and then (never deep)."""
        if s.depth == Depth.DEEP or self.rng.random() < self.search_switch:
            return self.rng.choice(_DEPTHS[:3])
        return s.depth

    def _hint_g4(self, s: JellyfishSnapshot) -> Depth:
        """1 byte, after groups 1/4/5: deep inside, surface out of the predator
        zone, replay the entry current for a few days after drifting out."""
        m = s.memory
        b = m[0]
        hints = [b & 3, (b >> 2) & 3]
        timer, was_in, feed_known = (b >> 4) & 3, (b >> 6) & 1, b >> 7
        # g4_breed_known: bit 4 = riding back, bit 5 = breeding current known
        breed_known = (b >> 5) & 1 if self.g4_breed_known else 1
        if self.g4_breed_known:
            timer &= 1
        depth = s.depth.value
        zone = self._target_zone(s)
        if self.g4_capacity and s.reproduction_capacity == 0:
            zone = _FEEDING  # nothing to breed: feed (juveniles mature sooner)
        in_target = s.in_feeding_zone if zone == _FEEDING else s.in_breeding_zone
        if in_target and not was_in and s.age_days >= 1 and depth != Depth.DEEP:
            hints[zone] = depth  # this current carried it in
            if zone == _FEEDING:
                feed_known = 1
            else:
                breed_known = 1
        if was_in and not in_target:
            timer = 1 if self.g4_breed_known else 3
        known = feed_known if zone == _FEEDING else breed_known
        # Stagger salt (Group 3 idea): on day 1, each jellyfish draws a
        # random sideways current and rides it for a few days, so the
        # population fans out instead of all searching the same lanes.
        # Byte 1 is free at 1-2 B: bits 0-1 = salt direction, bits 2-4 =
        # days remaining. Cleared once the target is known.
        salt_dir, salt_days = 0, 0
        if self.stagger_salt and len(m) > 1:
            salt_dir, salt_days = m[1] & 3, (m[1] >> 2) & 7
            if not known and salt_days == 0 and s.age_days <= 1:
                salt_dir = self.rng.randrange(4)
                salt_days = self.rng.randrange(1, 8)
            if known:
                salt_days = 0
            m[1] = salt_dir | salt_days << 2
        if s.in_predator_zone:
            choice = Depth.SURFACE
        elif salt_days and not known:
            choice = _DEPTHS[salt_dir]
            m[1] = salt_dir | (salt_days - 1) << 2
        elif in_target:
            choice, timer = Depth.DEEP, 0
        elif timer and known:
            choice = _DEPTHS[hints[zone]]
            if not self.g4_breed_known:
                timer -= 1  # 1-bit timer: ride until back inside
        elif known and self.rng.random() >= self.hint_explore_chance:
            choice = _DEPTHS[hints[zone]]
        else:
            choice = self._fast_search(s)
        m[0] = hints[0] | hints[1] << 2 | timer << 4 | int(in_target) << 6
        m[0] |= feed_known << 7
        if self.g4_breed_known:
            m[0] |= breed_known << 5
        return choice

    def _hint_depth(self, s: JellyfishSnapshot) -> Depth:
        if self.g4_style and (not self.layout.h or self.g4_two >= 2):
            return self._hint_g4(s)
        m = s.memory
        b = m[0]
        hints = [b & 3, (b >> 2) & 3]
        exit_hint, was_in, feed_known = (b >> 4) & 3, (b >> 6) & 1, b >> 7
        has_headings = self.layout.h > 0
        codes = m[1] if has_headings else 0
        depth = s.depth.value
        if has_headings:
            code = round(s.heading / 90) % 4
            codes = (codes & ~(3 << (2 * depth))) | (code << (2 * depth))
            m[1] = codes

        zone = self._target_zone(s)
        in_target = s.in_feeding_zone if zone == _FEEDING else s.in_breeding_zone
        if in_target and not was_in and s.age_days >= 1:
            hints[zone] = depth  # this current carried it in
            if zone == _FEEDING:
                feed_known = 1
        just_left = was_in and not in_target
        if just_left:
            exit_hint = depth
        m[0] = (
            hints[0]
            | hints[1] << 2
            | exit_hint << 4
            | int(in_target) << 6
            | feed_known << 7
        )

        if has_headings:
            sample = self._sampling(s)
            if sample is not None:
                return sample

        def code_of(d: int) -> int:
            return (codes >> (2 * d)) & 3

        if s.in_predator_zone:
            if has_headings:  # fastest current going the same way
                for d in range(4):
                    if code_of(d) == code_of(depth):
                        return _DEPTHS[d]
            return s.depth
        if in_target:
            for d in _SLOW_FIRST:
                if d.value != exit_hint and (
                    not has_headings or code_of(d.value) != code_of(exit_hint)
                ):
                    return d
            return _SLOW_FIRST[0]
        if just_left:
            if has_headings:  # take a current pointing back in
                back = (code_of(depth) + 2) % 4
                for d in _SLOW_FIRST:
                    if code_of(d.value) == back:
                        return d
            return self.rng.choice([d for d in _DEPTHS if d.value != depth])
        known = feed_known if zone == _FEEDING else 1
        if known and self.rng.random() >= self.hint_explore_chance:
            return _DEPTHS[hints[zone]]
        if self.g4_two == 1:
            return self._fast_search(s)
        return self._wander(s, 1.0)

    def _wander(self, s: JellyfishSnapshot, restless: float) -> Depth:
        if (
            self.rng.random()
            >= self.explore_switch_chance[s.depth.value] * restless * self.explore_scale
        ):
            return s.depth
        return self.rng.choices(_DEPTHS, weights=_SPEEDS)[0]

    # --------------------------------------------------------- vector mode
    def _vector_depth(self, s: JellyfishSnapshot) -> Depth:
        layout = self.layout
        m = s.memory
        hb = layout.header_bytes
        bits = int.from_bytes(m[:hb], "little")
        r, h = layout.r, layout.h
        r_mask, v_mask = self._r_mask, self._v_mask
        d_mask = self._d_mask
        fine_bits, fine_mask = self._fine_bits, self._fine_mask
        fine_per_km = self._fine_per_km
        fine_bits_d, fine_mask_d = self._fine_bits_d, self._fine_mask_d
        fine_per_km_d = self._fine_per_km_d
        rnd = self.rng.random

        res_x = bits & r_mask
        res_y = (bits >> r) & r_mask
        flags = (bits >> self._flag_at) & ((1 << layout.flags) - 1)
        count = layout.vectors
        vec = [(bits >> pos) & mask for pos, mask in zip(self._vec_pos, self._vec_mask)]
        headings = (bits >> self._head_at) & ((1 << (4 * h)) - 1) if h else 0
        gene = (bits >> self._gene_at) & ((1 << layout.gene) - 1)
        gene2 = (bits >> self._gene2_at) & ((1 << layout.gene2) - 1)

        age = s.age_days
        founder = s.birth_year == 1 and s.birth_day_of_year == 1
        newborn = age == 1 and not founder
        # 1. Account for yesterday's drift (a newborn has not moved yet).
        if age >= 2 or (age == 1 and founder):
            vx, vy = s.velocity
            fx, fy = vx * fine_per_km, vy * fine_per_km
            ix, iy = floor(fx), floor(fy)
            ix += (rnd() < fx - ix) + res_x
            iy += (rnd() < fy - iy) + res_y
            shift_x, shift_y = ix >> r, iy >> r
            # Breeding slot (d-scale) shift, from the pre-update leftovers.
            # It drifts only while it holds the birthplace; once feeding is
            # known it holds the fixed offset and must not move.
            feed_known = bool(flags & self._known_flag[_FEEDING])
            shift_dx = shift_dy = 0
            if not feed_known:
                fxd, fyd = vx * fine_per_km_d, vy * fine_per_km_d
                ixd, iyd = floor(fxd), floor(fyd)
                ixd += (rnd() < fxd - ixd) + res_x
                iyd += (rnd() < fyd - iyd) + res_y
                shift_dx, shift_dy = ixd >> r, iyd >> r
            res_x, res_y = ix & r_mask, iy & r_mask
            if shift_x or shift_y or shift_dx or shift_dy:
                breed_i = 2 * self._slot[_BREEDING] if not layout.single else -1
                for i in range(0, 2 * count, 2):
                    if i == breed_i:
                        if not feed_known:
                            vec[i] = (vec[i] - shift_dx) & d_mask
                            vec[i + 1] = (vec[i + 1] - shift_dy) & d_mask
                    else:
                        vec[i] = (vec[i] - shift_x) & self._vec_mask[i]
                        vec[i + 1] = (vec[i + 1] - shift_y) & self._vec_mask[i + 1]

        def load(name: int) -> tuple[float, float]:
            if name == _BREEDING:
                # d-scale decode of the breeding slot. Before feeding is
                # found it holds the birthplace B; after, it holds the
                # offset D from the feeding centre, so return F + D.
                out = []
                for value, res in ((vec[2], res_x), (vec[3], res_y)):
                    fine = ((value << r) - res) & fine_mask_d
                    if fine >= 1 << (fine_bits_d - 1):
                        fine -= 1 << fine_bits_d
                    out.append(fine / fine_per_km_d)
                if flags & self._known_flag[_FEEDING]:
                    fx, fy = load(_FEEDING)
                    return fx + out[0], fy + out[1]
                return out[0], out[1]
            i = 2 * self._slot[name]
            out = []
            for value, res in ((vec[i], res_x), (vec[i + 1], res_y)):
                fine = ((value << r) - res) & fine_mask
                if fine >= 1 << (fine_bits - 1):
                    fine -= 1 << fine_bits
                out.append(fine / fine_per_km)
            return out[0], out[1]

        def store(name: int, vector) -> None:
            if name == _BREEDING:
                for k, (km, res) in enumerate(((vector[0], res_x), (vector[1], res_y))):
                    steps = (km * fine_per_km_d + res) / (1 << r)
                    whole = floor(steps)
                    whole += rnd() < steps - whole
                    vec[2 + k] = whole & d_mask
                return
            i = 2 * self._slot[name]
            for k, (km, res) in enumerate(((vector[0], res_x), (vector[1], res_y))):
                steps = (km * fine_per_km + res) / (1 << r)
                whole = floor(steps)
                whole += rnd() < steps - whole
                vec[i + k] = whole & v_mask

        def refine(name: int, inside: bool) -> None:
            vector = load(name)
            distance = hypot(*vector)
            if inside != (distance <= _RADIUS):
                if distance < 1e-6:
                    # A (0,0) estimate means "centre is right here", which
                    # is wrong once the jellyfish has drifted out. Point it
                    # due east instead of an arbitrary direction.
                    vector = (_RADIUS, 0.0)
                else:
                    scale = _RADIUS / distance
                    vector = (vector[0] * scale, vector[1] * scale)
                store(name, vector)

        # 2. Headings, birthplace, genes.
        if h:
            shift = h * s.depth.value
            code = round(s.heading / 360 * (1 << h)) % (1 << h)
            headings = (headings & ~(((1 << h) - 1) << shift)) | (code << shift)
        if newborn:
            if not layout.single:
                store(_BREEDING, (0.0, 0.0))
            gene = self._mutate(gene, layout.gene)
            gene2 = self._mutate(gene2, layout.gene2)
        # 3. Zones.
        feed_flag = self._known_flag[_FEEDING]
        if not flags & feed_flag:
            if s.in_feeding_zone:
                birth = load(_BREEDING) if not layout.single else (0.0, 0.0)
                flags |= feed_flag
                feed_vec = (0.0, 0.0)
                store(_FEEDING, feed_vec)
                if not layout.single:
                    # Breeding slot now holds the offset D = B - F.
                    store(_BREEDING, (birth[0] - feed_vec[0], birth[1] - feed_vec[1]))
        else:
            refine(_FEEDING, s.in_feeding_zone)

        if layout.predator:
            pred_flag = self._known_flag[_PREDATOR]
            if not flags & pred_flag:
                if s.in_predator_zone:
                    flags |= pred_flag
                    store(_PREDATOR, (0.0, 0.0))
            else:
                refine(_PREDATOR, s.in_predator_zone)
            if layout.edge:
                edge_flag = self._known_flag[_EDGE]
                if s.in_predator_zone and not flags & edge_flag:
                    flags |= edge_flag
                    store(_EDGE, (0.0, 0.0))  # entry point of this pass
                elif not s.in_predator_zone and flags & edge_flag:
                    self._fix_from_chord(load(_EDGE), flags & pred_flag, load, store)
                    flags = (flags & ~edge_flag) | pred_flag

        # The grid is anchored on the feeding centre, so it needs no
        # position of its own; it is used once the feeding zone is found.
        anchor = load(_FEEDING) if layout.grid_x and flags & feed_flag else None
        if anchor is not None:
            cell = self._cell(-anchor[0], -anchor[1])
            byte, bit = hb + (cell >> 3), 1 << (cell & 7)
            if s.in_predator_zone:
                m[byte] |= bit
            else:
                m[byte] &= ~bit & 0xFF

        # 4. Write the header back (grid bytes come after it).
        bits = res_x | (res_y << r) | (flags << self._flag_at)
        for i, value in enumerate(vec):
            bits |= value << self._vec_pos[i]
        bits |= headings << self._head_at
        bits |= gene << self._gene_at
        bits |= gene2 << self._gene2_at
        m[:hb] = bits.to_bytes(hb, "little")

        # 5. Decide.
        if h:
            sample = self._sampling(s)
            if sample is not None:
                return sample
        caution = self._factor(gene, layout.gene)
        restless = self._factor(gene2, layout.gene2)
        feeding_season = self._target_zone(s) == _FEEDING
        known_target = (not feeding_season or flags & feed_flag) and not (
            layout.single and not feeding_season
        )
        if not self._planner:
            return self._targets_decision(
                s, load, feeding_season, known_target, headings, caution, restless
            )

        velocities = self._velocity_table(headings)
        predator = None
        if layout.predator and flags & self._known_flag[_PREDATOR]:
            predator = load(_PREDATOR)
        if not known_target:
            return self._explore_planner(s, velocities, predator, anchor, restless)
        target = load(_FEEDING if feeding_season else _BREEDING)
        in_target = s.in_feeding_zone if feeding_season else s.in_breeding_zone
        return self._plan(
            s,
            headings,
            velocities,
            target,
            in_target,
            predator,
            anchor,
            feeding_season,
            caution,
        )

    def _fix_from_chord(self, entry, predator_known, load, store) -> None:
        """Leaving the predator zone: the pass is a chord of a 200 km circle."""
        ex, ey = entry  # entry point, relative to here (about the exit)
        chord = hypot(ex, ey)
        if chord < 20.0 or chord >= 2 * _RADIUS:
            return
        mx, my = ex / 2, ey / 2
        d = sqrt(_RADIUS * _RADIUS - (chord / 2) ** 2)
        px, py = -ey / chord * d, ex / chord * d
        candidates = ((mx + px, my + py), (mx - px, my - py))
        if predator_known:
            old = load(_PREDATOR)
            best = min(candidates, key=lambda c: hypot(c[0] - old[0], c[1] - old[1]))
            store(_PREDATOR, ((best[0] + old[0]) / 2, (best[1] + old[1]) / 2))
        else:
            store(_PREDATOR, candidates[self.rng.random() < 0.5])

    _RIDE_DAYS = (1, 2, 4, 8, 12, 16, 24, 32, 40, 50)

    def _ride_choice(self, s, target, headings) -> Depth:
        """Pick the current whose ride (up to ~50 days, wrapping around the
        torus) passes closest to the target; days ridden cost a little."""
        table = self._velocity_table(headings)

        def score(d: Depth) -> float:
            vx, vy = table[d.value]
            best = float("inf")
            for days in self._RIDE_DAYS:
                dx = (target[0] - days * vx + 500.0) % _WORLD - 500.0
                dy = (target[1] - days * vy + 500.0) % _WORLD - 500.0
                best = min(best, hypot(dx, dy) + self.ride_day_cost * days)
            return best

        scores = {d: score(d) for d in _DEPTHS}
        best = min(scores, key=scores.get)
        if scores[s.depth] <= scores[best] + self.ride_hysteresis_km:
            return s.depth
        return best

    def _detour(self, aim, predator):
        """If the straight route to `aim` crosses the predator zone, aim at a
        waypoint beside the zone instead (on the side the route leans to)."""
        ax, ay = aim
        length2 = ax * ax + ay * ay
        if length2 < 1e-9:
            return aim
        px, py = predator
        t = max(0.0, min(1.0, (px * ax + py * ay) / length2))
        cx, cy = t * ax - px, t * ay - py  # predator centre -> closest point
        gap = hypot(cx, cy)
        clear = _RADIUS + self.route_margin_km
        if gap >= clear or hypot(ax - px, ay - py) < _RADIUS:
            return aim  # route is clear, or the target itself is inside
        if gap < 1e-6:  # dead centre: pass on the left of the route
            length = sqrt(length2)
            cx, cy, gap = -ay / length, ax / length, 1.0
        return px + cx / gap * clear, py + cy / gap * clear

    # --------------------------------------------------------------- grid
    def _cell(self, x: float, y: float) -> int:
        nx, ny = self.layout.grid_x, self.layout.grid_y
        cx = int((x % _WORLD) * nx / _WORLD) % nx
        cy = int((y % _WORLD) * ny / _WORLD) % ny
        return cy * nx + cx

    def _marked(self, m: bytearray, anchor, vx: float, vy: float) -> bool:
        """Was a predator sensed in the cell this current leads to?"""
        cell = self._cell(vx - anchor[0], vy - anchor[1])
        return bool(m[self.layout.header_bytes + (cell >> 3)] >> (cell & 7) & 1)

    # ------------------------------------------------- no planner (3-7 B)
    def _targets_decision(
        self, s, load, feeding_season, known_target, headings, caution, restless
    ):
        if not known_target:
            if self.fast_explore:
                return Depth.SURFACE if s.in_predator_zone else self._fast_search(s)
            if s.in_predator_zone:
                return s.depth
            return self._wander(s, restless)
        target = load(_FEEDING if feeding_season else _BREEDING)
        in_target = s.in_feeding_zone if feeding_season else s.in_breeding_zone
        if self.surface_escape and s.in_predator_zone and not in_target:
            return Depth.SURFACE
        vx, vy = s.velocity
        speed = hypot(vx, vy)
        ahead = hypot(target[0] - vx, target[1] - vy)
        if in_target:
            keep = ahead <= self.hold_radius_km * caution or ahead < hypot(*target)
        else:
            keep = speed > 0 and hypot(*target) - ahead >= self.min_progress * speed
        if self.torus_travel and self.layout.h and not in_target:
            return self._ride_choice(s, target, headings)
        if keep:
            return s.depth
        if self.layout.h:  # the current that brings it closest
            table = self._velocity_table(headings)
            return min(
                _DEPTHS,
                key=lambda d: hypot(
                    target[0] - table[d.value][0], target[1] - table[d.value][1]
                ),
            )
        return _DEPTHS[(s.depth.value + 1) % 4]

    # ---------------------------------------------------- planner (8+ B)
    def _explore_planner(self, s, velocities, predator, anchor, restless) -> Depth:
        m = s.memory
        safe = list(_DEPTHS)
        if predator is not None:
            danger = _RADIUS + 10.0
            safe = [
                d
                for d in safe
                if hypot(
                    predator[0] - velocities[d.value][0],
                    predator[1] - velocities[d.value][1],
                )
                >= danger
            ]
        if anchor is not None:
            safe = [
                d for d in safe if not self._marked(m, anchor, *velocities[d.value])
            ]
        if s.in_predator_zone and predator is None:
            vx, vy = s.velocity  # keep going the same way, fast, to get out
            return max(
                _DEPTHS,
                key=lambda d: velocities[d.value][0] * vx + velocities[d.value][1] * vy,
            )
        if not safe:
            return s.depth
        if s.depth in safe and (
            self.rng.random()
            >= self.explore_switch_chance[s.depth.value] * restless * self.explore_scale
        ):
            return s.depth
        return self.rng.choices(safe, weights=[d.speed for d in safe])[0]

    def _plan(
        self,
        s,
        headings,
        velocities,
        target,
        in_target,
        predator,
        anchor,
        feeding_season,
        caution,
    ) -> Depth:
        zone = _FEEDING if feeding_season else _BREEDING
        aim = target if predator is None else self._safe_aim(target, predator)
        if self.route_check and predator is not None and not in_target:
            aim = self._detour(aim, predator)
        drift_x, drift_y = self._drift(headings)
        riding = drift_x != 0.0 or drift_y != 0.0
        if riding:
            days_from_pass = s.day_of_year - self.pass_day[zone] + 1
            aim = (aim[0] + drift_x * days_from_pass, aim[1] + drift_y * days_from_pass)

        best_depth, best_cost = s.depth, float("inf")
        for index, (vx, vy) in enumerate(velocities):
            ax, ay = aim[0] - vx, aim[1] - vy
            if riding:
                cost = self._days_to_get_near(headings, ax, ay) + hypot(ax, ay) / 1000
                scale = self.predator_penalty_days
            elif in_target:
                cost = hypot(ax, ay)
                scale = self.predator_penalty_km
            else:
                cost = self._travel_days(headings, ax, ay, False)
                scale = self.predator_penalty_days
            scale *= caution
            if predator is not None:
                gap = hypot(predator[0] - vx, predator[1] - vy)
                if gap < _RADIUS:
                    cost += scale * (1.0 + (_RADIUS - gap) / _RADIUS)
                elif gap < _RADIUS + 25.0:
                    cost += scale * 0.5 * (_RADIUS + 25.0 - gap) / 25.0
            if anchor is not None and self._marked(s.memory, anchor, vx, vy):
                cost += scale * self.grid_penalty
            if cost < best_cost:
                best_depth, best_cost = _DEPTHS[index], cost
        return best_depth

    # Tuned by offline evolution (evolve.py, Dec 2026): for each memory size,
    # the best of 14 x 16 genomes on 6 training seeds, kept only where it beat the
    # defaults on 30 unseen seeds and held up on 20 more (2-7 bytes; 8 bytes did
    # not hold up). Other sizes keep the defaults.
    # ------------------------------------------------------ planner helpers
    def _safe_aim(self, target, predator):
        """Shift the aim point away from the predator zone when they overlap."""
        cx, cy = target[0] - predator[0], target[1] - predator[1]
        cx = (cx + 500.0) % _WORLD - 500.0
        cy = (cy + 500.0) % _WORLD - 500.0
        separation = hypot(cx, cy)
        wanted = _RADIUS + self.predator_extra_km + self.predator_margin_km
        if separation >= wanted or separation < 1e-6:
            return target
        shift = min(150.0, wanted - separation) / separation
        return target[0] + cx * shift, target[1] + cy * shift

    def _drift(self, headings: int) -> tuple[float, float]:
        """Slowest net drift any mix of the four currents can achieve.

        It is (0, 0) when the currents can cancel out, which lets a jellyfish
        hold its position. Otherwise it is the point closest to zero that a
        mix of currents can reach.
        """
        drift = self._drifts.get(headings)
        if drift is not None:
            return drift
        table = self._velocity_table(headings)
        best = min(table, key=lambda v: hypot(*v))
        for i in range(4):
            for j in range(i + 1, 4):
                (ax, ay), (bx, by) = table[i], table[j]
                dx, dy = bx - ax, by - ay
                length = dx * dx + dy * dy
                if length < 1e-9:
                    continue
                t = min(1.0, max(0.0, -(ax * dx + ay * dy) / length))
                point = (ax + t * dx, ay + t * dy)
                if hypot(*point) < hypot(*best):
                    best = point
        for i in range(4):
            for j in range(i + 1, 4):
                for k in range(j + 1, 4):
                    a, b, c = table[i], table[j], table[k]
                    d1 = a[0] * b[1] - a[1] * b[0]
                    d2 = b[0] * c[1] - b[1] * c[0]
                    d3 = c[0] * a[1] - c[1] * a[0]
                    if (d1 >= 0 and d2 >= 0 and d3 >= 0) or (
                        d1 <= 0 and d2 <= 0 and d3 <= 0
                    ):
                        best = (0.0, 0.0)
        if hypot(*best) < self.min_drift_km:
            best = (0.0, 0.0)
        self._drifts[headings] = best
        return best

    def _days_to_get_near(self, headings: int, x: float, y: float) -> float:
        """Fewest days to get within `ride_tolerance_km` of a drifting point.

        Getting exactly onto a drifting point is often impossible from one
        side of it, so being close counts as arriving.
        """
        x = (x + 500.0) % _WORLD - 500.0
        y = (y + 500.0) % _WORLD - 500.0
        key = (int(x // _TIME_CELL_KM), int(y // _TIME_CELL_KM))
        cache = self._near.get(headings)
        if cache is None:
            cache = self._near[headings] = {}
        days = cache.get(key)
        if days is None:
            reach = self.ride_tolerance_km
            days = self._travel_days(headings, x, y, True)
            if hypot(x, y) <= reach:
                days = 0.0
            else:
                for ox, oy in _RING:
                    near = self._travel_days(
                        headings, x + ox * reach, y + oy * reach, True
                    )
                    days = min(days, near)
            cache[key] = days
        return days

    def _travel_days(self, headings: int, x: float, y: float, riding: bool) -> float:
        """Fewest days of drifting needed to cover the vector (x, y).

        Any trip can be made with at most two currents, so try every pair,
        for the direct route and for routes that wrap around the ocean.
        With `riding`, the destination itself moves at the slowest drift, so
        the currents are measured relative to it.
        """
        x = (x + 500.0) % _WORLD - 500.0
        y = (y + 500.0) % _WORLD - 500.0
        key = (int(x // _TIME_CELL_KM), int(y // _TIME_CELL_KM))
        cache_key = (headings, riding)
        cache = self._times.get(cache_key)
        if cache is None:
            cache = self._times[cache_key] = {}
        days = cache.get(key)
        if days is not None:
            return days

        pairs = self._pairs.get(cache_key)
        if pairs is None:
            pairs = []
            table = self._velocity_table(headings)
            if riding:
                wx, wy = self._drift(headings)
                table = [(vx - wx, vy - wy) for vx, vy in table]
            for i in range(4):
                for j in range(i + 1, 4):
                    (ax, ay), (bx, by) = table[i], table[j]
                    det = ax * by - ay * bx
                    if abs(det) > 1e-6:
                        pairs.append((by / det, -bx / det, -ay / det, ax / det))
            self._pairs[cache_key] = pairs

        cx = (key[0] + 0.5) * _TIME_CELL_KM
        cy = (key[1] + 0.5) * _TIME_CELL_KM
        wraps = (0, -1, 1, -2, 2) if self.wrap_routes else (0,)
        best = _UNREACHABLE_DAYS + hypot(cx, cy)
        for wrap_x in wraps:
            tx = cx + wrap_x * _WORLD
            for wrap_y in wraps:
                ty = cy + wrap_y * _WORLD
                for p, q, r, t in pairs:
                    a = p * tx + q * ty
                    if a < 0:
                        continue
                    b = r * tx + t * ty
                    if b >= 0 and a + b < best:
                        best = a + b
        cache[key] = best
        return best


EVOLVED = {
    2: {
        "predator_penalty_days": 8.0,
        "predator_penalty_km": 89.165,
        "predator_margin_km": 29.02,
        "predator_extra_km": 0.0,
        "grid_penalty": 1.5,
        "ride_tolerance_km": 47.2445,
        "pass_day_feed": 157.8918,
        "pass_day_breed": 305.0,
        "explore_scale": 1.026,
        "hint_explore_chance": 0.0,
        "gene_mutation_chance": 0.2531,
        "hold_radius_km": 119.1403,
        "min_progress": 0.3,
        "breed_spare_days": 4,
    },
    3: {
        "predator_penalty_days": 13.9006,
        "predator_penalty_km": 300.0,
        "predator_margin_km": 54.8891,
        "predator_extra_km": 10.9393,
        "grid_penalty": 0.3753,
        "ride_tolerance_km": 50.0,
        "pass_day_feed": 134.0602,
        "pass_day_breed": 300.0022,
        "explore_scale": 0.8107,
        "hint_explore_chance": 0.0192,
        "gene_mutation_chance": 0.25,
        "hold_radius_km": 73.8039,
        "min_progress": 0.508,
        "breed_spare_days": 8,
    },
    4: {
        "predator_penalty_days": 18.3988,
        "predator_penalty_km": 232.8918,
        "predator_margin_km": 0.0,
        "predator_extra_km": 0.0,
        "grid_penalty": 0.6686,
        "ride_tolerance_km": 24.4827,
        "pass_day_feed": 111.4282,
        "pass_day_breed": 321.2993,
        "explore_scale": 0.8588,
        "hint_explore_chance": 0.0264,
        "gene_mutation_chance": 0.034,
        "hold_radius_km": 78.9204,
        "min_progress": 0.8143,
        "breed_spare_days": 11,
    },
    5: {
        "predator_penalty_days": 11.2512,
        "predator_penalty_km": 300.0,
        "predator_margin_km": 60.1932,
        "predator_extra_km": 0.5373,
        "grid_penalty": 0.0,
        "ride_tolerance_km": 50.0,
        "pass_day_feed": 141.8886,
        "pass_day_breed": 300.5681,
        "explore_scale": 1.0,
        "hint_explore_chance": 0.0938,
        "gene_mutation_chance": 0.25,
        "hold_radius_km": 50.7724,
        "min_progress": 0.6707,
        "breed_spare_days": 6,
    },
    6: {
        "predator_penalty_days": 18.5768,
        "predator_penalty_km": 187.9016,
        "predator_margin_km": 51.6034,
        "predator_extra_km": 4.027,
        "grid_penalty": 2.3157,
        "ride_tolerance_km": 16.4723,
        "pass_day_feed": 121.4798,
        "pass_day_breed": 310.9845,
        "explore_scale": 2.9236,
        "hint_explore_chance": 0.0,
        "gene_mutation_chance": 0.4338,
        "hold_radius_km": 28.0221,
        "min_progress": 0.5602,
        "breed_spare_days": 13,
    },
    7: {
        "predator_penalty_days": 20.9322,
        "predator_penalty_km": 890.2524,
        "predator_margin_km": 42.1,
        "predator_extra_km": 0.0541,
        "grid_penalty": 2.2361,
        "ride_tolerance_km": 35.58,
        "pass_day_feed": 175.0,
        "pass_day_breed": 294.0445,
        "explore_scale": 1.0222,
        "hint_explore_chance": 0.1158,
        "gene_mutation_chance": 0.3161,
        "hold_radius_km": 44.0049,
        "min_progress": 0.3193,
        "breed_spare_days": 3,
    },
}


def apply_evolved(player, brain: AdaptiveBrain, memory_size: int) -> None:
    """Use the evolved settings for this memory size, if there are any."""
    for name, value in EVOLVED.get(memory_size, {}).items():
        if name == "pass_day_feed":
            brain.pass_day = (value, brain.pass_day[1])
        elif name == "pass_day_breed":
            brain.pass_day = (brain.pass_day[0], value)
        elif name == "breed_spare_days":
            player.BREED_SPARE_DAYS = int(value)
        else:
            setattr(brain, name, value)
