"""
Summer: be in the feeding zone. Winter: spawn in the breeding zone. In between,
wait wherever it is safe and leave in time to arrive before the next deadline.
All state lives in the jellyfish's memory (see memory.py).
"""

import random
from math import cos, hypot, inf, radians, sin

from core.action import Action
from core.constants import DAYS_PER_YEAR, ZONE_RADIUS
from core.depth import Depth
from core.geometry import wrap
from core.player import Player
from core.seasons import Season
from core.snapshot import JellyfishSnapshot
from players.group8 import extras, genes, homing, tiny, zones
from players.group8.memory import State, layout_for, load, save
from players.group8.navigation import (
    Velocities,
    delta,
    dwell,
    escape,
    greedy,
    min_drift,
    plan,
    safe_aims,
    safe_anchor,
)

BREEDING_CENTER = (0.0, 0.0)
FIRST_SUMMER_DAY = 91
FIRST_WINTER_DAY = 271
MIN_ZONE_SEPARATION = 2 * ZONE_RADIUS
WAYPOINT_REACHED = 120.0
EDGE_FRACTION = 0.75
SPAWN_SLACK = 5  # spare winter days kept beyond one per remaining offspring


class Player8(Player):
    """Group 8's jellyfish."""

    def __init__(
        self, memory_size: int, lifetime_days: int, rng: random.Random
    ) -> None:
        super().__init__(memory_size, lifetime_days, rng)
        self.layout = layout_for(memory_size)
        self.features = extras.features_for(memory_size)

    def act(self, s: JellyfishSnapshot) -> Action:
        original = s.birth_year == 1 and s.birth_day_of_year == 1
        founder = original and s.age_days == 0
        newborn = not original and s.age_days == 1
        if self.layout is None:
            small = homing if len(s.memory) >= homing.MIN_BYTES else tiny
            return small.act(s, self.rng, newborn, founder)

        state = load(s.memory, self.layout)
        if founder:
            state.was_breed = True
        elif newborn:
            # born where the parent stood, so there is no drift to add yet
            state.genes = genes.mutate(state.genes, self.layout.genes, self.rng)
        else:
            # The sensed velocity is the drift from the previous turn.
            state.pos = (
                wrap(state.pos[0] + s.velocity[0]),
                wrap(state.pos[1] + s.velocity[1]),
            )

        if self.features.bits:
            state.extra = extras.load(s.memory, self.features)
            if newborn:
                extras.forget_journey(state.extra)

        self._learn_heading(s, state)
        self._observe_zones(s, state, first_turn=founder or newborn)
        if state.extra is not None:
            extras.observe(s, state, state.extra, founder or newborn)
        depth = self._choose_depth(s, state)

        state.was_feed = s.in_feeding_zone
        state.was_breed = s.in_breeding_zone
        state.was_pred = s.in_predator_zone
        save(s.memory, self.layout, state, self.rng)
        if state.extra is not None:
            extras.save(s.memory, state.extra, self.rng)
        return Action(Depth(depth))

    # ------------------------------------------------------------- sensing
    @staticmethod
    def _learn_heading(s: JellyfishSnapshot, state: State) -> None:
        headings = list(state.headings)
        headings[s.depth] = s.heading
        state.headings = tuple(headings)

    def _observe_zones(
        self, s: JellyfishSnapshot, state: State, first_turn: bool
    ) -> None:
        velocity = (0.0, 0.0) if first_turn else s.velocity
        crossed_into_feed = s.in_feeding_zone and not state.was_feed
        was_feed = s.in_feeding_zone if first_turn else state.was_feed
        was_breed = s.in_breeding_zone if first_turn else state.was_breed
        was_pred = s.in_predator_zone if first_turn else state.was_pred

        # The breeding centre is the origin: correcting it shifts everything else.
        origin = BREEDING_CENTER
        if s.in_breeding_zone or was_breed:
            moved = zones.refine(
                origin, state.pos, velocity, s.in_breeding_zone, was_breed
            )
            shift = delta(origin, moved)
            state.pos = self._shifted(state.pos, shift)
            state.feed = self._shifted(state.feed, shift)
            if state.pred is not None:
                state.pred = self._shifted(state.pred, shift)
            if state.extra is not None:
                extras.shift(state.extra, shift)

        if state.feed_known:
            state.feed = zones.refine(
                state.feed, state.pos, velocity, s.in_feeding_zone, was_feed
            )
        elif s.in_feeding_zone:
            state.feed = zones.first_estimate(state.pos, velocity, crossed_into_feed)
            state.feed_known = True

        if self.layout.pred:
            if state.pred is not None:
                state.pred = zones.refine(
                    state.pred, state.pos, velocity, s.in_predator_zone, was_pred
                )
            elif s.in_predator_zone:
                state.pred = zones.first_estimate(state.pos, velocity, not was_pred)

    @staticmethod
    def _shifted(point, shift):
        return wrap(point[0] - shift[0]), wrap(point[1] - shift[1])

    # ------------------------------------------------------------ deciding
    def _velocities(self, s: JellyfishSnapshot, state: State) -> Velocities:
        velocities = {}
        for depth, heading in zip(Depth, state.headings):
            if heading is not None:
                angle = radians(heading)
                velocities[int(depth)] = (
                    depth.speed * sin(angle),
                    -depth.speed * cos(angle),
                )
        velocities[int(s.depth)] = s.velocity
        return velocities

    def _choose_depth(self, s: JellyfishSnapshot, state: State) -> int:
        for depth, heading in zip(Depth, state.headings):
            if heading is None:
                return depth  # visit each current once to learn its direction

        velocities = self._velocities(s, state)
        traits = genes.decode(state.genes, self.layout.genes)
        breed = BREEDING_CENTER
        capacity = s.reproduction_capacity
        to_breed = s.season in (Season.FALL, Season.WINTER) and capacity > 0

        if s.in_predator_zone and state.pred is not None:
            if not (to_breed or state.feed_known):
                return escape(state.pos, state.pred, velocities, state.feed)
            # Pressing on may beat the quickest exit: let the route cost decide.
            goal = breed if to_breed else state.feed
            route = self._route(state, goal, velocities, traits)
            if route.days == inf:  # no known mix of currents gets there
                return escape(state.pos, state.pred, velocities, goal)
            return route.depth

        if s.season == Season.SUMMER:
            if s.in_feeding_zone:
                return dwell(state.pos, state.feed, velocities, state.pred)
            return self._seek_feeding(state, velocities, traits)

        hover = hypot(*min_drift(velocities)) < 1e-6
        # One offspring per day, so arriving mid-winter can still be early enough.
        # A negative margin (a heritable trait) means planning to arrive late.
        latest = DAYS_PER_YEAR - capacity - SPAWN_SLACK
        breed_by = min(FIRST_WINTER_DAY - traits.margin, latest)
        if to_breed:
            if s.in_breeding_zone:
                return dwell(state.pos, breed, velocities, state.pred)
            can_wait = s.season == Season.FALL and s.in_feeding_zone and hover
            if can_wait:
                route = self._route(state, breed, velocities, traits)
                # A past trip can reveal that the planner underestimates travel time.
                needed = max(route.days, extras.trip_days(state.extra, True))
                if needed < breed_by - s.day_of_year:
                    return dwell(state.pos, state.feed, velocities, state.pred)
            return self._route(
                state,
                breed,
                velocities,
                traits,
                deadline=max(0, breed_by - s.day_of_year),
            ).depth

        # Nothing left to spawn: the next deadline is the start of summer.
        if s.in_feeding_zone and hover:
            return dwell(state.pos, state.feed, velocities, state.pred)
        if not state.feed_known:
            return self._seek_feeding(state, velocities, traits)
        route = self._route(state, state.feed, velocities, traits)
        days_left = (FIRST_SUMMER_DAY - s.day_of_year) % DAYS_PER_YEAR
        if s.in_breeding_zone:
            needed = max(route.days, extras.trip_days(state.extra, False))
            if needed + traits.margin < days_left:
                return dwell(state.pos, breed, velocities, state.pred)
        if s.in_feeding_zone:
            return dwell(state.pos, state.feed, velocities, state.pred)
        return self._route(
            state,
            state.feed,
            velocities,
            traits,
            deadline=max(0, days_left - traits.margin),
        ).depth

    def _route(
        self, state: State, center, velocities: Velocities, traits, deadline=None
    ):
        """Route to a zone, aiming for whichever part of it is quickest."""
        dx, dy = delta(center, state.pos)
        distance = hypot(dx, dy) or 1.0
        reach = traits.aim * ZONE_RADIUS
        near = (center[0] + dx / distance * reach, center[1] + dy / distance * reach)
        aims = [center, near]
        # A conservative interior edge leaves room for estimation error.
        edge = EDGE_FRACTION * ZONE_RADIUS
        aims.append(
            (center[0] + dx / distance * edge, center[1] + dy / distance * edge)
        )
        drift = min_drift(velocities)
        speed = hypot(*drift)
        if speed > 1e-6:  # cannot hover: arriving upstream gives the longest stay
            aims = [
                (
                    center[0] - drift[0] / speed * reach,
                    center[1] - drift[1] / speed * reach,
                ),
                center,
            ]
        # If we can hover, an arrival facing the other zone may shorten the return trip.
        if speed <= 1e-6 and state.feed_known:
            next_center = state.feed if center == BREEDING_CENTER else BREEDING_CENTER
            rx, ry = delta(center, next_center)
            length = hypot(rx, ry) or 1.0
            return_side = (
                center[0] + edge * rx / length,
                center[1] + edge * ry / length,
            )
            aims.append(return_side)
            if state.pred is not None:
                aims.append(safe_anchor(center, state.pred))
        if center == state.feed:
            spot = extras.good_spot(state.extra, center)
            if spot is not None:
                aims.append(spot)
        route = plan(
            state.pos,
            safe_aims(center, aims, state.pred),
            velocities,
            state.pred,
            traits.predator_weight,
            deadline,
        )
        if route is None:
            return greedy(state.pos, center, velocities)
        return route

    def _seek_feeding(self, state: State, velocities: Velocities, traits) -> int:
        if state.feed_known:
            return self._route(state, state.feed, velocities, traits).depth
        # Explore: the feeding zone is at least two radii from the breeding zone.
        here = hypot(*delta(state.pos, state.feed))
        from_breed = hypot(*delta(BREEDING_CENTER, state.feed))
        stale = here < WAYPOINT_REACHED or from_breed < MIN_ZONE_SEPARATION
        mapped = state.extra is not None and state.extra.features.visited
        if mapped and (stale or extras.is_visited(state.extra, state.feed)):
            waypoint = extras.next_waypoint(state.extra, state.pos, self.rng)
            if waypoint is not None:
                state.feed, stale = waypoint, False
        if stale:
            while True:
                waypoint = (self.rng.uniform(0, 1000), self.rng.uniform(0, 1000))
                if (
                    hypot(*delta(BREEDING_CENTER, waypoint)) >= MIN_ZONE_SEPARATION
                    and hypot(*delta(state.pos, waypoint)) >= 2 * WAYPOINT_REACHED
                ):
                    break
            state.feed = waypoint
        route = plan(
            state.pos, [state.feed], velocities, state.pred, traits.predator_weight
        )
        return route.depth if route else int(Depth.SURFACE)
