import random
from itertools import pairwise
from math import ceil, cos, hypot, sin, tau

from core.action import Action
from core.constants import OCEAN_SIZE
from core.depth import Depth
from core.player import Player
from core.seasons import Season
from core.snapshot import JellyfishSnapshot
from players.group10 import dead_reckoning, navigation

SEARCH, INSIDE, RETURN = 0, 1, 2
RETURN_GIVE_UP = 15


class Player10(Player):
    """Group 10's jellyfish.

    With 8+ bytes of memory it keeps a chart in memory (`dead_reckoning.py`:
    position, zone points, predator centre, current headings) and navigates
    by it (`navigation.py`):

    1. Original jellyfish spend their first days visiting each depth once to
       learn the four current headings. Offspring inherit them.
    2. Pick the goal zone for the season: breeding while it still has
       offspring to spawn this fall / winter, feeding otherwise (it waits at
       the feeding zone for summer).
    3. Inside the goal zone: hold position at the stored hold point (first
       the estimated centre). If that spot is in the predator zone, the hold
       point moves away from it. Outside: ride the mix of currents toward it
       that best trades travel time against days in the predator zone.
    4. Goal zone never seen: lawnmower search (`navigation.sweep`).

    With less memory there is no chart, so a jellyfish stays in its goal zone
    by hovering: it alternates two currents whose drifts cancel.
    4-5 bytes (`_tiny`) store the four headings and hover on the best pair.
    1-3 bytes (`_micro`) store one current that opposes DEEP; off season half
    of those lineages rest and half cruise.
    `_sense_only` holds the memory-free rules: half the 4-5 byte lineages play
    them, and so does everyone in an ocean whose currents all point one way.

    With a lifetime of about one year, births wait for late winter
    (`_hold_births`).
    """

    ESCAPE = Depth.SURFACE  # 40 km/day
    FAST_CRUISE = Depth.SURFACE  # 40 km/day
    CRUISE = Depth.SHALLOW  # 20 km/day
    LINGER = Depth.DEEP  # 5 km/day

    # How far the hold point jumps when it turns out to be in the predator zone.
    RELOCATE_KM = 40.0

    # Chance per day of riding a random depth instead of the planned one.
    # 0.02 cost no speed over seeds 1-48; 0.05+ delayed 10x growth by a year.
    EXPLORE_PROB = 0.02

    # Slow down when the zone is open or about to open.
    FEEDING_SEASONS = (Season.SPRING, Season.SUMMER)
    BREEDING_SEASONS = (Season.FALL, Season.WINTER)

    def __init__(self, memory_size: int, lifetime_days: int, rng: random.Random):
        super().__init__(memory_size, lifetime_days, rng)
        # Depends only on the memory size, never on a particular jellyfish.
        self.layout = dead_reckoning.layout_for(memory_size)
        self._tiny_ok = memory_size >= 4

    def act(self, snapshot: JellyfishSnapshot) -> Action:
        action = self._decide(snapshot)
        if self._hold_births(snapshot):
            action = Action(action.depth, action.eat, False)
        return action

    # A jellyfish dies exactly `lifetime_days` after birth, before it acts.
    # With a lifetime of one year, a baby born on winter day d therefore dies
    # on day d of the next winter and can only breed on days 271..d-1. Born
    # in the first days of winter it never breeds: the population shrank every
    # year and was extinct by year 8 in all 33 lifetime-1 settings we ran.
    # So a parent waits. It starts giving birth on BIRTH_LATEST_START, or
    # earlier if it has only its capacity plus BIRTH_SPARE_DAYS days left.
    #
    # The start day trades speed against staying power. Each generation's
    # last baby is born 1 + BIRTH_SPARE_DAYS days earlier than its parent was,
    # so from day 316 the last-born line still has a full winter in year 15;
    # from day 301 it runs short around year 11. Over those 33 settings, 13
    # reached 10,000 with any start day, and the mean rank among the ten
    # groups was 4.98 with no fixed day, 4.86 for 331, 4.70 for 316.
    BIRTH_SPARE_DAYS = 2
    BIRTH_LATEST_START = 316

    def _hold_births(self, s: JellyfishSnapshot) -> bool:
        """True if this jellyfish should not give birth yet today."""
        capacity, day = s.reproduction_capacity, s.day_of_year
        if capacity <= 0 or s.season != Season.WINTER:
            return False
        if day >= self.BIRTH_LATEST_START:
            return False
        if day + self.lifetime_days > 720:
            return False  # a baby born today lives through all of next winter
        last_day = min(360, day + self.lifetime_days - s.age_days - 1)
        return last_day - day + 1 - capacity > self.BIRTH_SPARE_DAYS

    def _decide(self, snapshot: JellyfishSnapshot) -> Action:
        if self.layout is None:
            if self._tiny_ok:
                return self._tiny(snapshot)
            return self._micro(snapshot)
        chart = dead_reckoning.decode(snapshot.memory, self.layout)
        dead_reckoning.update(chart, snapshot, self.layout)
        action = self._navigate(snapshot, chart)
        dead_reckoning.encode(chart, snapshot.memory, self.layout)
        return action

    def _navigate(self, s: JellyfishSnapshot, chart: dead_reckoning.Chart) -> Action:
        # An original rides one depth deeper each day for its first four
        # days, recording each current's heading. Offspring inherit them.
        known = dead_reckoning.headings_known(s)
        if known < 4:
            chart.set_heading(s.depth, s.heading, self.layout)
            if known < 3:
                return Action(Depth(known + 1))
        # Bet hedging: a parent and its offspring share memory and position,
        # so without this a whole lineage makes every decision together, and
        # one wrong chart or route dooms it all. An occasional random depth
        # spreads them out. The chart stays right: it integrates the actual
        # drift (`s.velocity`), not the depth we chose.
        if self._one_way([chart.heading(d, self.layout) for d in Depth]):
            return self._sense_only(s)
        if self.rng.random() < self.EXPLORE_PROB and not s.in_predator_zone:
            return Action(self.rng.choice(tuple(Depth)))
        vels = self._velocities(s, chart)

        zone, inside = self._goal(s)
        vector = chart.vector_to(zone, self.layout)
        predator = chart.vector_to(dead_reckoning.PREDATOR, self.layout)
        if vector is None:
            return Action(self._search(s, vels, predator))
        if inside:
            if s.in_predator_zone and self.RELOCATE_KM > 0:
                vector = self._relocate(chart, zone, predator)
            # Hold on the side of the zone away from the predator.
            return Action(
                navigation.hold(navigation.safe_target(vector, predator), vels)
            )
        day_phase = navigation.phase((s.year - 1) * 360 + s.day_of_year)
        depth = navigation.steer(vector, vels, predator, day_phase, s.depth)
        if depth is None:
            depth = self._search(s, vels, predator)
        return Action(depth)

    def _velocities(self, s: JellyfishSnapshot, chart) -> list[tuple[float, float]]:
        """Velocity of every current; today's is exact, the rest from memory."""
        vels = chart.velocities(self.layout)
        vels[s.depth] = s.velocity
        return vels

    def _relocate(
        self,
        chart: dead_reckoning.Chart,
        zone: str,
        predator: tuple[float, float] | None,
    ) -> tuple[float, float]:
        """Move the stored hold point: this spot is inside the predator zone.

        The point steps away from the estimated predator centre (randomly if
        that is unknown or right here). The in/out corrections keep it inside
        the goal zone, and once it lands on a safe spot it stops moving.
        Offspring inherit the safe spot.
        """
        hx, hy = chart.vector_to(zone, self.layout)
        dx, dy = (hx - predator[0], hy - predator[1]) if predator else (0.0, 0.0)
        norm = hypot(dx, dy)
        if norm < 1.0:
            angle = self.rng.uniform(0, tau)
            dx, dy, norm = cos(angle), sin(angle), 1.0
        cx, cy = chart.zones[zone]
        cx += self.RELOCATE_KM * dx / norm
        cy += self.RELOCATE_KM * dy / norm
        chart.zones[zone] = (cx % OCEAN_SIZE, cy % OCEAN_SIZE)
        return chart.vector_to(zone, self.layout)

    def _goal(self, s: JellyfishSnapshot) -> tuple[str, bool]:
        if s.reproduction_capacity > 0 and s.season in self.BREEDING_SEASONS:
            return dead_reckoning.BREEDING, s.in_breeding_zone
        return dead_reckoning.FEEDING, s.in_feeding_zone

    def _search(self, s: JellyfishSnapshot, vels, predator=None) -> Depth:
        """Sweep for the goal zone; inside the predator zone, get out first.

        Only the escape knows where the predator is. Bending the sweep around
        it as well left gaps in the search: over seeds 1-24, four oceans took
        a year longer to grow 10x, and on seed 23 the originals kept skirting
        the predator zone until all ten were eaten.
        """
        if s.in_predator_zone:
            return navigation.escape(vels, predator) if predator else self.ESCAPE
        day_index = (s.year - 1) * 360 + s.day_of_year
        return navigation.sweep(day_index, vels)

    # If all four currents point within a narrow cone (the largest gap
    # between neighbouring headings is at least this many degrees, i.e. a
    # spread of 60 degrees or less), we cannot hold position or move sideways
    # in any useful way, and the chart's hold/steer logic loses to the simple
    # rules (seed 2: spread 49 degrees). The chart still wins at spreads of
    # 105 degrees and up. Stored headings are rounded to 22.5 or 45 degrees,
    # so a 90 degree cut-off misfired (seed 4, true spread 105, read as 90).
    # A half-plane test (gap >= 180) fires on about half of all oceans.
    ONE_WAY_GAP = 300.0

    @classmethod
    def _one_way(cls, headings: list[float]) -> bool:
        h = sorted(x % 360 for x in headings)
        gaps = [b - a for a, b in pairwise(h)] + [h[0] + 360 - h[-1]]
        return max(gaps) >= cls.ONE_WAY_GAP

    @staticmethod
    def _opposite(vels, v) -> Depth | None:
        """Depth whose drift opposes v by >= 3 km/day, else None."""
        speed = hypot(*v)
        if speed < 1e-9:
            return None
        best, best_val = None, 3.0
        for d in range(4):
            along = -(vels[d][0] * v[0] + vels[d][1] * v[1]) / speed
            if along > best_val:
                best, best_val = Depth(d), along
        return best

    def _tiny(self, s: JellyfishSnapshot) -> Action:
        """4-5 bytes. Each lineage plays sense-only or the memory strategy."""
        m = s.memory
        strat = (m[3] >> 2) & 1  # 0 = memory strategy, 1 = plain sense-only
        if dead_reckoning.is_original(s) and s.age_days == 0:
            strat = int(self.rng.random() < 0.5)
        if strat:
            m[3] = 1 << 2
            return self._sense_only(s)

        heads = [(m[d >> 1] >> (4 * (d & 1))) & 15 for d in range(4)]
        mode, slot, count = m[2] & 3, (m[2] >> 2) & 3, m[2] >> 4
        was_goal = m[3] & 1
        learned = m[3] >> 4  # bit d set = heading of depth d is stored

        here = int(s.depth)
        if not (learned >> here) & 1:  # record whatever current we are on
            heads[here] = round(s.heading * 16 / 360) % 16
            learned |= 1 << here
        forced = None
        if learned != 15 and not s.in_predator_zone:
            forced = Depth(next(d for d in range(4) if not (learned >> d) & 1))
        vels = [navigation.velocity(d, h * 22.5) for d, h in zip(Depth, heads)]
        vels[here] = s.velocity

        breeding = s.reproduction_capacity > 0 and s.season in self.BREEDING_SEASONS
        inside = s.in_breeding_zone if breeding else s.in_feeding_zone
        if breeding != bool(was_goal):  # goal switched: forget the old zone
            mode, count = SEARCH, 0

        if forced is not None:
            depth = forced
        elif s.in_predator_zone:
            depth = Depth.SURFACE
            mode, count = SEARCH, 0
        elif inside:
            if mode != INSIDE:  # just entered: keep riding the entry current
                speed = max(hypot(*s.velocity), 5.0)
                mode, slot, count = INSIDE, here, min(15, ceil(130 / speed))
            if count > 0:
                depth, count = Depth(slot), count - 1
            else:  # settled: stay put on the pair of currents that best cancel
                day_index = (s.year - 1) * 360 + s.day_of_year
                depth = navigation.hover(day_index, vels)
        elif mode == INSIDE:  # just stepped out: head back
            opp = self._opposite(vels, s.velocity)
            if opp is None:
                mode = SEARCH
                depth = navigation.sweep((s.year - 1) * 360 + s.day_of_year, vels)
            else:
                slot = int(opp)
                mode, count, depth = RETURN, 5, opp
        elif mode == RETURN and count > 0:
            depth, count = Depth(slot), count - 1
        else:
            mode = SEARCH
            depth = navigation.sweep((s.year - 1) * 360 + s.day_of_year, vels)
        if forced is None and self._one_way([h * 22.5 for h in heads]):
            depth = self._sense_only(s).depth

        m[0] = heads[0] | (heads[1] << 4)
        m[1] = heads[2] | (heads[3] << 4)
        m[2] = mode | (slot << 2) | (count << 4)
        m[3] = int(breeding) | (learned << 4)  # bit 2 (strategy) stays 0
        return Action(depth)

    # --- 1-3 bytes --------------------------------------------------------
    # DEEP days to ride per day on the counter-current, by counter-current
    # (surface, shallow, medium) and by how squarely it opposes DEEP
    # (0: not enough to hover, 1: about 135 degrees, 2: about 157.5, 3: about
    # 180). It is the speed ratio times the cosine of the angle off opposite.
    # The last row is "no counter-current".
    _DEEP_DAYS = ((0, 6, 7, 8), (0, 3, 4, 4), (0, 1, 2, 2), (0, 0, 0, 0))
    PUSH_DAYS = 3  # keep riding the current that carried us into a zone
    SEARCH_LEAD_DAYS = 30  # start looking for a zone this long before it opens
    STEP_BACK_PROB = 0.75  # chance per day to keep trying to drift back in
    # Off season, outside its next zone, a lineage either rests on DEEP or
    # cruises at random on surface / shallow, for good. Neither wins
    # everywhere. Resting did better on random oceans. But where the surface
    # current runs along one closed line (due east on the sheltered map),
    # resting drifts off the line through the zone and the sprint never finds
    # it: at 1 byte, cruising did 8 or more times better on five named maps.
    # Lineages that drew well outbreed the others. Compared with everyone
    # resting, this split took the 3-year population at 1 byte from 3.3x to
    # 7.6x over the 13 named maps and from 2.9x to 2.4x over 40 random oceans.
    CRUISE_SHARE = 0.5

    def _micro(self, s: JellyfishSnapshot) -> Action:
        """1-3 bytes: hover in the goal zone on DEEP and one counter-current.

        An original spends its first five days riding each current once
        (`_micro_survey`) and keeps the one that most squarely opposes DEEP.
        Inside its goal zone a jellyfish then rides DEEP, with a day on the
        counter-current every few days to cancel the drift. Outside, it races
        on the surface while the zone is open or about to open; otherwise it
        rests on DEEP or cruises, whichever its lineage drew (`CRUISE_SHARE`).
        Offspring inherit the byte.

        Byte 0: bits 0-1 counter-current depth (3 = none), bits 2-3 how
        squarely it opposes DEEP (row and column of `_DEEP_DAYS`), bit 4 set
        for a cruising lineage, bits 6-7 entry-push days left (0 = settled in
        the zone).
        """
        m = s.memory
        if dead_reckoning.is_original(s) and s.age_days <= 4:
            action = self._micro_survey(s)
            if action is not None:
                return action
        counter, quality = m[0] & 3, (m[0] >> 2) & 3
        cruising, push = (m[0] >> 4) & 1, m[0] >> 6
        deep_days = self._DEEP_DAYS[counter][quality]

        day = s.day_of_year
        if s.reproduction_capacity > 0 and day > 180:
            inside = s.in_breeding_zone
            searching = day >= 271 - self.SEARCH_LEAD_DAYS
        else:
            inside = s.in_feeding_zone
            searching = 91 - self.SEARCH_LEAD_DAYS <= day <= 180

        if s.in_predator_zone:
            push, depth = self.PUSH_DAYS, self.ESCAPE
        elif inside:
            if push > 0 and s.depth != Depth.DEEP:
                push, depth = push - 1, s.depth  # push on, away from the edge
            else:
                push = 0
                day_index = (s.year - 1) * 360 + day
                on_counter = deep_days and day_index % (deep_days + 1) == 0
                depth = Depth(counter) if on_counter else Depth.DEEP
        elif push == 0 and deep_days and self.rng.random() < self.STEP_BACK_PROB:
            # Drifted out while hovering: step back on the pair's other current.
            depth = Depth(counter) if s.depth == Depth.DEEP else Depth.DEEP
        else:
            push = self.PUSH_DAYS
            if searching:
                depth = self.FAST_CRUISE
            elif cruising:
                depth = self.rng.choice((self.FAST_CRUISE, self.CRUISE))
            else:
                depth = self.LINGER
        m[0] = counter | (quality << 2) | (cruising << 4) | (push << 6)
        return Action(depth)

    def _micro_survey(self, s: JellyfishSnapshot) -> Action | None:
        """Days 1-5 of an original: find the current that best opposes DEEP.

        Rides DEEP, MEDIUM, SHALLOW and SURFACE in turn. On the last day it
        stores the result in byte 0 (see `_micro`), draws whether this lineage
        rests or cruises off season, and returns None. Until then: bits 0-3
        DEEP's heading in 22.5 degree sectors, bits 4-5 the best
        counter-current so far, bits 6-7 how squarely it opposes DEEP.
        """
        m, age = s.memory, s.age_days
        if age == 0:
            m[0] = 0
            return Action(Depth.DEEP)
        sector = round(s.heading * 16 / 360) % 16
        if age == 1:  # riding DEEP: note its heading, no counter-current yet
            m[0] = sector | (3 << 4)
            return Action(Depth.MEDIUM)
        deep, best, best_quality = m[0] & 15, (m[0] >> 4) & 3, m[0] >> 6
        diff = abs(sector - deep)
        quality = max(0, min(diff, 16 - diff) - 5)  # 6, 7, 8 sectors -> 1, 2, 3
        if quality > best_quality:  # ties go to the slower current, tried first
            best, best_quality = int(s.depth), quality
        if age < 4:
            m[0] = deep | (best << 4) | (best_quality << 6)
            return Action(Depth(s.depth - 1))
        cruising = int(self.rng.random() < self.CRUISE_SHARE)
        m[0] = best | (best_quality << 2) | (cruising << 4) | (self.PUSH_DAYS << 6)
        return None

    def _sense_only(self, s: JellyfishSnapshot) -> Action:
        """The memory-free rules (the class docstring says who plays them)."""
        if s.in_predator_zone:
            return Action(self.ESCAPE)

        if s.in_feeding_zone and s.season in self.FEEDING_SEASONS:
            return Action(self.LINGER)

        can_reproduce = s.reproduction_capacity > 0
        if s.in_breeding_zone and can_reproduce and s.season in self.BREEDING_SEASONS:
            return Action(self.LINGER)

        # If not in a zone it wants to stay in.
        missing_feeding = s.season == Season.SUMMER
        missing_breeding = s.season == Season.WINTER and can_reproduce
        if missing_feeding or missing_breeding:
            return Action(self.FAST_CRUISE)

        # Off season: rest on the slow current. This used to cruise at random
        # on surface / shallow. Over 40 random oceans and the 13 named maps,
        # resting doubled the 3-year population at 4 bytes, and at 64 bytes it
        # turned the three one-way maps from near extinction into growth.
        return Action(self.LINGER)
