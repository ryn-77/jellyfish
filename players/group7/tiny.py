"""Strategy for memories too small for a useful map (1-4 bytes).

With no room for a position, a jellyfish can only react to what it senses.
What it *can* keep is which current found each zone, and how to hover: a
founder spends its first days measuring the currents and picks a partner
current that, ridden on a fixed share of days between Deep days, cancels
Deep's drift. Inside a zone it hovers, so it stays all season instead of
drifting out. Lineages whose choices work have young, and those young
inherit them.

Byte 0 once set up:
    bits 6-7  food current (0 surface, 1 shallow, 2 medium; never 3)
    bits 4-5  hover share code (see SHARE_SCALE)
    bits 2-3  hover partner (0-2), 3 = none (ride Deep)
    bits 0-1  home current
While a founder is surveying (year 1, days 1-8), bits 6-7 are 11 and bits
0-5 hold Deep's heading in 64ths of a turn.
"""

from __future__ import annotations

from math import cos, floor, hypot, radians, sin

from core.action import Action
from core.depth import Depth
from core.seasons import Season
from core.snapshot import JellyfishSnapshot

ACTIONS = tuple(Action(d) for d in Depth)
SURFACE, DEEP = ACTIONS[0], ACTIONS[3]
SPEEDS = tuple(d.speed for d in Depth)


def seasonal(s: JellyfishSnapshot) -> Action:
    """Sit (slowest current) where we need to be, race (fastest) otherwise."""
    if s.in_predator_zone:
        return SURFACE
    if s.season == Season.SUMMER and not s.in_feeding_zone:
        return SURFACE
    if s.season == Season.WINTER and s.reproduction_capacity and not s.in_breeding_zone:
        return SURFACE
    return DEEP


SURVEYING = 0xC0
# Partners tried in order (slowest first: smaller hops while hovering), in
# passes with a looser drift bound each time.
SURVEY_ORDER = (2, 1, 0)
SURVEY_BOUNDS = (1.2, 2.5, 4.0)  # km/day of leftover drift
SURVEY_LAST = 2 + len(SURVEY_ORDER) * len(SURVEY_BOUNDS)
# Share of days on the partner, relative to the share that cancels Deep
# exactly when the partner flows straight against it.
SHARE_SCALE = (0.55, 0.7, 0.85, 1.0)
# Tuned over 96 configs (1-3 B, J 5-100, S 1-15, 16 oceans): searching from
# day 46, heading home from day 241 and rarely switching currents beat
# 46/181/48 days (mean rank against the class 3.29 -> 2.65).
FEED_START = 46  # day of year to start looking for food
BREED_START = 241  # day of year to start heading home (with capacity)
SWITCH = 1 / 120  # daily chance, while searching, to try another current
NEXT = (1, 2, 0, 0)  # surface -> shallow -> medium -> surface


def _vel(depth: int, heading: float) -> tuple[float, float]:
    a = radians(heading)
    return SPEEDS[depth] * sin(a), -SPEEDS[depth] * cos(a)


def _share(partner: int, code: int) -> float:
    anti = SPEEDS[3] / (SPEEDS[3] + SPEEDS[partner])
    return anti * SHARE_SCALE[code]


def _hover_fit(partner: int, deep_heading: float, heading: float):
    """(leftover drift km/day, best share code) for hovering with partner."""
    vd, vx = _vel(3, deep_heading), _vel(partner, heading)
    best = None
    for code in range(len(SHARE_SCALE)):
        f = _share(partner, code)
        drift = hypot(f * vx[0] + (1 - f) * vd[0], f * vx[1] + (1 - f) * vd[1])
        if best is None or drift < best[0]:
            best = (drift, code)
    return best


def _pack(food: int, code: int, partner: int, home: int) -> int:
    return (food << 6) | (code << 4) | (partner << 2) | home


class Tiny:
    """Seasonal pacing that hovers in zones and learns which current finds
    each zone."""

    def __init__(self, memory_size: int, rng):
        self.rng = rng
        self.size = memory_size

    def act(self, s: JellyfishSnapshot) -> Action:
        return self.hover(s)

    # ------------------------------------------------------------ hover
    def survey(self, s: JellyfishSnapshot) -> Action | None:
        """Founder's first days: find a partner current to hover with.
        Returns today's action, or None once the survey is over."""
        mem = s.memory
        day = s.day_of_year
        if day == 1:
            mem[0] = SURVEYING
            return DEEP
        b = mem[0]
        if b & SURVEYING != SURVEYING:
            return None  # already settled
        if day == 2:
            deep_q = round(s.heading * 64 / 360) % 64
            mem[0] = SURVEYING | deep_q
            return ACTIONS[SURVEY_ORDER[0]]
        step = day - 3  # we rode candidate `step` yesterday
        partner = SURVEY_ORDER[step % len(SURVEY_ORDER)]
        bound = SURVEY_BOUNDS[step // len(SURVEY_ORDER)]
        deep_heading = (b & 63) * 360 / 64
        drift, code = _hover_fit(partner, deep_heading, s.heading)
        if drift <= bound:
            mem[0] = _pack(0, code, partner, 0)
            return None
        if step + 1 >= len(SURVEY_ORDER) * len(SURVEY_BOUNDS):
            mem[0] = _pack(0, 0, 3, 0)  # nothing cancels Deep: just ride Deep
            return None
        return ACTIONS[SURVEY_ORDER[(step + 1) % len(SURVEY_ORDER)]]

    def hover(self, s: JellyfishSnapshot) -> Action:
        mem = s.memory
        founder = s.birth_year == 1 and s.birth_day_of_year == 1
        if founder and s.year == 1 and s.day_of_year <= SURVEY_LAST:
            act = self.survey(s)
            if act is not None:
                return act
        b = mem[0]
        if b & SURVEYING == SURVEYING:  # survey cut short (should not happen)
            b = mem[0] = _pack(0, 0, 3, 0)
        food, code, partner, home = b >> 6, (b >> 4) & 3, (b >> 2) & 3, b & 3

        if s.in_predator_zone:
            return SURFACE
        day = s.day_of_year
        cap = s.reproduction_capacity
        if day > 180 and cap > 0:
            inside, looking, which = s.in_breeding_zone, day >= BREED_START, "home"
        elif day <= 180:
            inside, looking, which = s.in_feeding_zone, day >= FEED_START, "food"
        else:  # nothing left to do this year: stay put
            inside, looking, which = True, False, None

        if inside or not looking:
            return self._hold(s, partner, code)
        # Search with the current that found this zone last time; now and
        # then try another one.
        if self.rng.random() < SWITCH:
            if which == "food":
                food = NEXT[food]
            else:
                home = NEXT[home]
            mem[0] = _pack(food, code, partner, home)
        return ACTIONS[food if which == "food" else home]

    def _hold(self, s: JellyfishSnapshot, partner: int, code: int) -> Action:
        if partner == 3:
            return DEEP
        t = (s.year - 1) * 360 + s.day_of_year
        f = _share(partner, code)
        on = floor((t + 1) * f) - floor(t * f) >= 1
        return ACTIONS[partner] if on else DEEP
