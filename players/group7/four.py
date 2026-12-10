"""Strategy for 4-5 bytes: current headings plus where food is, relative to us.

    byte 0  headings of Surface and Shallow (4 bits each, 16ths of a turn)
    byte 1  headings of Medium and Deep
    byte 2  bits 1-7 food x offset from us (128ths of the ocean), bit 0 and
    byte 3  bits 1-7 food y offset, bit 0: together the home current (2 bits)

    byte 4  (5 B) the breeding point relative to food, 4 bits per axis
            (16ths of the ocean); 0 = not known yet

Food (0, 0) means not found yet. There is no stored position: the food
offset moves by the exact current we drifted on each day (stochastic
rounding keeps it unbiased), and every in/out reading near the zone pulls
it back within reach. At 4 B home needs no bits: like the 1-3 B strategy,
we ride the current that found home last time, and hover once there. At
5 B, whenever we are in the breeding zone we note where it is relative to
food (newborns, born there, know it at once), and plan the trip home.
"""

from __future__ import annotations

from math import floor, hypot

from core.action import Action
from core.constants import OCEAN_SIZE, ZONE_RADIUS
from core.depth import Depth
from core.snapshot import JellyfishSnapshot
from players.group7 import planner

ACTIONS = tuple(Action(d) for d in Depth)
SURFACE, DEEP = ACTIONS[0], ACTIONS[3]
CELL = OCEAN_SIZE / 128  # km per food-offset unit
R = ZONE_RADIUS / CELL
HOME = (500.0, 500.0)  # arbitrary frame origin for the planner: we sit here
FEED_START = 46  # day of year to start heading for food (as tiny.py)
BREED_START = 241  # day of year to start heading home (as tiny.py)
SWITCH = 1 / 120  # daily chance, while searching for home, to try another current
HOME_CELL = OCEAN_SIZE / 16  # km per unit of the home offset (5 B and up)
# With a home point (5 B) the trip is planned, so we can leave earlier: day
# 211 beat 241 (20 oceans x 16 settings, mean population 1843 -> 2273).
HOME_BREED = 211
RAND_SWITCH = 12.0  # food search: mean days on one current
NEXT = (1, 2, 0, 0)


def _wrap(v: int) -> int:
    return (v + 64) % 128 - 64


def first_turn(s: JellyfishSnapshot) -> bool:
    """Founders act on their birth day, newborns first act the next day,
    and neither has drifted yet."""
    founder = s.birth_year == 1 and s.birth_day_of_year == 1
    return s.age_days == 0 or (s.age_days == 1 and not founder)


class Four:
    def __init__(self, memory_size: int, rng):
        self.rng = rng
        self.size = memory_size

    # ------------------------------------------------------------ memory
    @staticmethod
    def headings(mem) -> tuple[int, int, int, int]:
        return (mem[0] >> 4, mem[0] & 15, mem[1] >> 4, mem[1] & 15)

    @staticmethod
    def set_heading(mem, depth: int, heading: float) -> None:
        q = round(heading * 16 / 360) % 16
        i, hi = divmod(depth, 2)
        if hi == 0:
            mem[i] = (mem[i] & 0x0F) | (q << 4)
        else:
            mem[i] = (mem[i] & 0xF0) | q

    @staticmethod
    def food(mem):
        x, y = mem[2] >> 1, mem[3] >> 1
        if x == 0 and y == 0:
            return None
        return _wrap(x), _wrap(y)

    @staticmethod
    def set_food(mem, point) -> None:
        if point is None:
            x = y = 0
        else:
            x, y = round(point[0]) % 128, round(point[1]) % 128
            if x == 0 and y == 0:
                x = 1
        mem[2] = (x << 1) | (mem[2] & 1)
        mem[3] = (y << 1) | (mem[3] & 1)

    @staticmethod
    def home_current(mem) -> int:
        return ((mem[2] & 1) << 1) | (mem[3] & 1)

    @staticmethod
    def set_home_current(mem, d: int) -> None:
        mem[2] = (mem[2] & 0xFE) | (d >> 1)
        mem[3] = (mem[3] & 0xFE) | (d & 1)

    @staticmethod
    def home(mem):
        """Breeding point relative to food, in HOME_CELL units (5 B up)."""
        if len(mem) < 5 or mem[4] == 0:
            return None
        return ((mem[4] >> 4) + 8) % 16 - 8, ((mem[4] & 15) + 8) % 16 - 8

    @staticmethod
    def set_home(mem, h) -> None:
        if h is None:
            mem[4] = 0
            return
        b = ((h[0] % 16) << 4) | (h[1] % 16)
        mem[4] = b or 1

    def update_home(self, s: JellyfishSnapshot, food):
        """Inside the breeding zone (and clear of the predator) we know where
        home is: here. Store it relative to food when the stored point is
        not already inside the zone near us."""
        mem = s.memory
        if len(mem) < 5 or food is None:
            return None
        h = self.home(mem)
        if s.in_breeding_zone and not s.in_predator_zone:
            here = (-food[0] * CELL, -food[1] * CELL)  # us relative to food, km
            if (
                h is None
                or hypot(h[0] * HOME_CELL - here[0], h[1] * HOME_CELL - here[1])
                > 0.6 * ZONE_RADIUS
            ):
                h = (round(here[0] / HOME_CELL), round(here[1] / HOME_CELL))
                self.set_home(mem, h)
                h = self.home(mem)
        return h

    # ------------------------------------------------------------ update
    def update_food(self, s: JellyfishSnapshot) -> tuple[int, int] | None:
        mem = s.memory
        food = self.food(mem)
        inside = s.in_feeding_zone
        vx, vy = (0.0, 0.0) if first_turn(s) else s.velocity
        vx, vy = vx / CELL, vy / CELL
        if food is None:
            if inside:
                speed = hypot(vx, vy)
                k = 0.25 * R / speed if speed > 0 else 0.0
                food = (vx * k, vy * k)
                self.set_food(mem, food)
            return self.food(mem)
        # Food moves against our drift; stochastic rounding keeps it fair.
        x = _wrap(food[0] - floor(vx + self.rng.random()))
        y = _wrap(food[1] - floor(vy + self.rng.random()))
        d = hypot(x, y)
        if inside and d > 0.8 * R:
            # We are in the zone but think its centre is far: trust here.
            x, y = x * 0.25, y * 0.25
        elif not inside and d < R:
            if d < 1:
                x, y = -vx, -vy
                d = hypot(x, y) or 1.0
                if hypot(x, y) == 0:
                    x, y = 1.0, 0.0
            x, y = x * 1.05 * R / d, y * 1.05 * R / d
        self.set_food(mem, (x, y))
        return self.food(mem)

    # ------------------------------------------------------------ act
    def act(self, s: JellyfishSnapshot) -> Action:
        mem = s.memory
        founder = s.birth_year == 1 and s.birth_day_of_year == 1
        # The snapshot shows the current at our depth exactly: keep it.
        self.set_heading(mem, int(s.depth), s.heading)
        if founder and s.year == 1 and s.day_of_year <= 3:
            return ACTIONS[s.day_of_year]  # visit Shallow, Medium, Deep

        food = self.update_food(s)
        if s.in_predator_zone:
            return SURFACE
        from players.group7.player import collinear

        day = s.day_of_year
        if collinear(self.headings(mem), 4):
            return self.one_way(s)
        model = planner.current_model(self.headings(mem), 4)
        t = (s.year - 1) * 360 + day
        cap = s.reproduction_capacity

        home = self.update_home(s, food)
        if day > 180 and cap > 0:
            if s.in_breeding_zone:
                return self.hover(model, t)
            if home is not None and food is not None and day >= HOME_BREED:
                hx = (food[0] * CELL + home[0] * HOME_CELL) % OCEAN_SIZE
                hy = (food[1] * CELL + home[1] * HOME_CELL) % OCEAN_SIZE
                if hypot(min(hx, OCEAN_SIZE - hx), min(hy, OCEAN_SIZE - hy)) < 20:
                    self.set_home(mem, None)  # we are there and it is not
                else:
                    target = (HOME[0] + hx, HOME[1] + hy)
                    return ACTIONS[planner.travel(HOME, target, model, t, None)]
            if day >= BREED_START:
                home = self.home_current(mem)
                if home == 3:
                    home = 0
                if self.rng.random() < SWITCH:
                    home = NEXT[home]
                    self.set_home_current(mem, home)
                return ACTIONS[home]
            # wait for home time near food
        if food is None:
            return ACTIONS[self.search(s, model)]
        if day <= 180 and day < FEED_START and not s.in_feeding_zone:
            return self.hover(model, t)
        target = (HOME[0] + food[0] * CELL, HOME[1] + food[1] * CELL)
        return ACTIONS[
            planner.hold(HOME, target, model, t, None, lead=0, need=90)
            if s.in_feeding_zone or hypot(*food) * CELL < 2 * ZONE_RADIUS
            else planner.travel(HOME, target, model, t, None)
        ]

    @staticmethod
    def one_way(s: JellyfishSnapshot) -> Action:
        """Every current flows the same way, so there is nothing to steer
        with: sit (Deep) where we need to be or until it is time to go,
        otherwise race (Surface) around the ocean."""
        day, cap = s.day_of_year, s.reproduction_capacity
        if day > 180 and cap > 0:
            go = not s.in_breeding_zone and day >= BREED_START
        elif day <= 180:
            go = not s.in_feeding_zone and day >= FEED_START
        else:
            go = False
        return SURFACE if go else DEEP

    def hover(self, model, t: int) -> Action:
        """Ride the slowest mix of two currents: (nearly) stay put."""
        a, b, f = model.mix
        if f >= 0.999:
            return ACTIONS[a]
        if f <= 0.001:
            return ACTIONS[b]
        return ACTIONS[a] if planner.bresenham(t, f) else ACTIONS[b]

    def search(self, s: JellyfishSnapshot, model) -> int:
        from players.group7.player import search_pair

        pair = search_pair(model.vels)
        depth = int(s.depth)
        if depth not in pair:
            depth = pair[self.rng.randrange(2)]
        if self.rng.random() < 1.0 / RAND_SWITCH:
            depth = pair[depth == pair[0]]
        return depth
