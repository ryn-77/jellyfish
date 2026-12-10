"""Group 3's jellyfish: explore, find the feeding zone, then commute.

Design: players/group3/docs/algorithm.md. All per-jellyfish state lives in the
jellyfish memory (see memory.py); the math lives in navigation.py. Everything
here is a pure function of (snapshot, decoded memory).
"""

from __future__ import annotations

import contextvars
import os
import random
from dataclasses import dataclass
from math import hypot

from core import constants
from core.action import Action
from core.depth import Depth
from core.player import Player
from core.seasons import Season
from core.snapshot import JellyfishSnapshot
from players.group3 import navigation, tiny
from players.group3.memory import (MAXIMUM_BORDER_SAMPLES,
                                   MAXIMUM_INTERIOR_POINTS_PER_ZONE,
                                   JellyfishMemory, Mode, Point, ZoneIndex,
                                   ZoneKnowledge, read_memory,
                                   required_memory_bytes, stores_movement_plan,
                                   stores_salt, write_memory)
from players.group3.schedule import (LAST_DAY_OF_SUMMER, WINTER_START_DAY,
                                     should_leave_for_breeding,
                                     should_leave_for_feeding)
from players.group3.strategies import Strategies
from players.group3.tiny import default_policy

# Loitering jellyfish head back to their anchor beyond this distance.
MAXIMUM_DISTANCE_FROM_ANCHOR_KM = 100.0
# Re-plans allowed when a travel plan ends outside the target zone.
MAXIMUM_TRAVEL_RETRIES = 2
# Safety margin when deciding whether we can still reach the breeding zone.
BREEDING_ARRIVAL_MARGIN_DAYS = 5
# Mode changes chained within one day (guards against handler ping-pong).
MAXIMUM_MODE_TRANSITIONS_PER_DAY = 6

LAST_DAY_OF_WINTER = constants.DAYS_PER_YEAR
START_POSITION: Point = (0.0, 0.0)  # every stored position is relative to it
FALLBACK_DEPTH = Depth.DEEP
# Interior points are only remembered when this far from the stored ones.
MINIMUM_INTERIOR_POINT_SPACING_KM = 40.0
# A stored center this inconsistent with what we sense is thrown away.
CENTER_CONTRADICTION_TOLERANCE_KM = 60.0


@dataclass(frozen=True)
class _ActContext:
    """Everything `act` knows that the pure helpers need. Not jellyfish state."""

    strategies: Strategies
    memory_size: int
    rng: random.Random
    # 8-byte chart tweak: the anchor bits hold the predator center.
    chart_predator: bool = False
    # Copy of the player RNG at construction. School coins come from here so
    # they match the four-byte split and do not consume salt draws.
    school_rng: random.Random | None = None
    lifetime_days: int | None = None


_ACT: contextvars.ContextVar[_ActContext] = contextvars.ContextVar("group3_act")


def _ctx() -> _ActContext:
    return _ACT.get()


def _resolve_tiny_policy(explicit: str | None, memory_size: int) -> str:
    """Chart, route, or sweep. Unset follows the bake-off winners."""
    if explicit is None:
        explicit = os.environ.get("GROUP3_TINY")
    if explicit is None or explicit.strip().lower() in ("", "auto"):
        return default_policy(memory_size)
    name = explicit.strip().lower()
    if name not in (
        "shuttle",
        "chart",
        "route",
        "sweep",
        "pace",
        "atlas",
        "stack",
        "commute",
    ):
        raise ValueError(f"unknown tiny policy {name!r}")
    return name


class Player3(Player):
    """Group 3's jellyfish policy (stateless: memory is `snapshot.memory`)."""

    def __init__(
        self,
        memory_size,
        lifetime_days,
        rng,
        strategies=None,
        tiny_policy=None,
        tiny_tweak=None,
    ):
        super().__init__(memory_size, lifetime_days, rng)
        # None reads GROUP3_STRATEGIES. Unset is season, predator, sprint, rim, and park.
        self.strategies = Strategies.resolve(strategies)
        self.tiny_policy = _resolve_tiny_policy(tiny_policy, memory_size)
        if tiny_tweak is None:
            tiny_tweak = os.environ.get("GROUP3_TINY_TWEAK") == "1"
        self.tiny_tweak = bool(tiny_tweak)
        self.school_rng: random.Random | None = None
        if hasattr(rng, "getstate"):
            self.school_rng = random.Random()
            self.school_rng.setstate(rng.getstate())

    def act(self, snapshot: JellyfishSnapshot) -> Action:
        if (
            self.tiny_policy == "shuttle"
            and self.memory_size == 1
            and self.lifetime_days == 2 * constants.DAYS_PER_YEAR
        ):
            return one_byte_recovery(snapshot, self.rng)

        action = self._choose_action(snapshot)
        if (
            self.tiny_policy == "shuttle"
            and self.memory_size in (8, 16)
            and self.lifetime_days == constants.DAYS_PER_YEAR
            and snapshot.season == Season.WINTER
            and snapshot.in_breeding_zone
            and not snapshot.in_predator_zone
            and snapshot.reproduction_capacity > 0
        ):
            # Leave enough days to use the capacity, plus a buffer for drift.
            remaining_days = min(
                LAST_DAY_OF_WINTER - snapshot.day_of_year + 1,
                self.lifetime_days - snapshot.age_days,
            )
            if remaining_days > snapshot.reproduction_capacity + 10:
                return Action(action.depth, action.eat, reproduce=False)
        return action

    def _choose_action(self, snapshot: JellyfishSnapshot) -> Action:
        # The shuttle is the whole player until headings and a position fit.
        # After that, one-heading and opposite-lane oceans still shuttle
        # (see choose_depth) and every other ocean uses the mode machine.
        if self.tiny_policy == "shuttle" and self.memory_size < 8:
            from players.group3.tiny import shuttle_act

            return shuttle_act(snapshot, self.rng, self.memory_size)
        mode_machine = self.tiny_policy in ("shuttle", "commute") or (
            self.tiny_policy == "chart" and self.memory_size >= 4
        )
        if not mode_machine:
            from players.group3.tiny import act as tiny_act

            return tiny_act(
                snapshot, self.rng, self.memory_size, self.tiny_policy, self.tiny_tweak
            )
        return self._machine(snapshot, self.memory_size)

    def _machine(self, snapshot: JellyfishSnapshot, memory_size: int) -> Action:
        if memory_size < required_memory_bytes(memory_size):
            # Not enough memory for this design: drift slowly, eat and breed.
            return Action(FALLBACK_DEPTH)

        machine_size = memory_size
        chart_predator = False
        token = _ACT.set(
            _ActContext(
                self.strategies,
                machine_size,
                self.rng,
                chart_predator,
                self.school_rng,
                lifetime_days=self.lifetime_days,
            )
        )
        try:
            state = read_memory(
                snapshot.memory,
                chart_predator=chart_predator,
                memory_size=machine_size,
            )
            update_knowledge(state, snapshot)
            chosen_depth = choose_depth(state, snapshot)
            write_memory(
                snapshot.memory,
                state,
                self.rng,
                chart_predator=chart_predator,
                memory_size=machine_size,
            )
        finally:
            _ACT.reset(token)
        # Eating / reproducing are no-ops outside the right zone and season.
        return Action(chosen_depth, eat=True, reproduce=True)


def one_byte_recovery(snapshot: JellyfishSnapshot, rng: random.Random) -> Action:
    """Try one alternate current after drifting out of the feeding zone."""
    memory = snapshot.memory
    held_food_bit = 1 << 7
    if snapshot.age_days == 0 and memory[0] == 0:
        memory[0] = rng.randrange(1, held_food_bit)
    was_holding_food = bool(memory[0] & held_food_bit)
    memory[0] &= held_food_bit - 1

    breeding = tiny._wants_breeding(
        snapshot, tiny.SWEEP_TRAVEL_DAYS, tiny._capacity(snapshot, None)
    )
    if snapshot.in_predator_zone:
        return Action(Depth.SURFACE)
    if tiny._in_goal(snapshot, breeding):
        if not breeding:
            memory[0] |= held_food_bit
        return Action(Depth.DEEP)

    sideways_depth = tiny._sweep_sideways(memory)
    if was_holding_food and not breeding:
        return Action(Depth.MEDIUM if sideways_depth == Depth.DEEP else sideways_depth)

    phase = (
        snapshot.day_of_year - 1 + tiny._sweep_offset(memory, 1)
    ) % tiny.SWEEP_CYCLE_DAYS
    return Action(Depth.SURFACE if phase < tiny.SWEEP_SURFACE_DAYS else sideways_depth)


# ------------------------------------------------------------------ sensing
def is_original_jellyfish(snapshot: JellyfishSnapshot) -> bool:
    """Originals are the only jellyfish born on day 1 of year 1."""
    return snapshot.birth_year == 1 and snapshot.birth_day_of_year == 1


def is_newborn_first_day(snapshot: JellyfishSnapshot) -> bool:
    """True on an offspring's first act(): it has not drifted yet."""
    return snapshot.age_days == 1 and not is_original_jellyfish(snapshot)


def sensed_zone_membership(snapshot: JellyfishSnapshot) -> dict[ZoneIndex, bool]:
    return {
        ZoneIndex.FEEDING: snapshot.in_feeding_zone,
        ZoneIndex.BREEDING: snapshot.in_breeding_zone,
        ZoneIndex.PREDATOR: snapshot.in_predator_zone,
    }


def update_knowledge(state: JellyfishMemory, snapshot: JellyfishSnapshot) -> None:
    """Fold today's senses into memory before deciding anything."""
    if not state.is_initialized:
        initialize_original(state, snapshot)
    elif is_newborn_first_day(snapshot):
        initialize_newborn(state, snapshot)
    else:
        # snapshot.velocity is the current we drifted with since yesterday.
        state.position = navigation.wrap_point(
            navigation.add_vectors(state.position, snapshot.velocity)
        )
        record_zone_border_crossings(state, snapshot)

    review_zone_knowledge(state, snapshot)
    record_current_heading(state, snapshot)
    record_feeding_entry_point(state, snapshot)
    count_eating_day(state, snapshot)


def initialize_original(state: JellyfishMemory, snapshot: JellyfishSnapshot) -> None:
    """Day 1 of a first-generation jellyfish: blank memory, start exploring."""
    state.is_initialized = True
    state.mode = Mode.DISCOVER_CURRENTS
    state.position = START_POSITION
    # One draw per original, once the salt byte exists. Offspring inherit it.
    if stores_salt(_ctx().memory_size):
        state.salt = _ctx().rng.randrange(256)
    remember_zone_membership(state, snapshot)


def initialize_newborn(state: JellyfishMemory, snapshot: JellyfishSnapshot) -> None:
    """First day of an offspring: keep the parent's map, reset personal state.

    The inherited position is already correct (born at the parent's position
    and not moved since), so there is no dead-reckoning update today.
    """
    state.mode = Mode.AT_BREEDING
    clear_plan(state)
    state.lifetime_eat_days = 0
    state.summer_feed_days = 0
    state.patience = 0
    state.linger = 0
    state.been_inside = False
    state.predator_exit = False
    state.current_day_in_plan = 0
    # Rebase until the breeding anchor fits. After that the child is born at
    # the parent's position, so the parent's coordinates are already its frame.
    from players.group3.layout import field_present

    if not field_present(_ctx().memory_size, "breed_known"):
        origin = state.position
        if state.feeding_entry_point_known:
            state.feeding_entry_point = navigation.wrap_point(
                navigation.torus_displacement(origin, state.feeding_entry_point)
            )
        predator = state.zones[ZoneIndex.PREDATOR]
        keep_predator = predator.center_known and field_present(
            _ctx().memory_size, "pred_known"
        )
        if keep_predator:
            predator.center = navigation.wrap_point(
                navigation.torus_displacement(origin, predator.center)
            )
        state.position = START_POSITION
        for zone in state.zones:
            if keep_predator and zone is predator:
                continue
            zone.center_known = False
    remember_zone_membership(state, snapshot)


def remember_zone_membership(
    state: JellyfishMemory, snapshot: JellyfishSnapshot
) -> None:
    for zone_index, is_inside in sensed_zone_membership(snapshot).items():
        state.zones[zone_index].was_inside_yesterday = is_inside


def record_current_heading(state: JellyfishMemory, snapshot: JellyfishSnapshot) -> None:
    """Store the direction of the current at today's depth if still unknown."""
    depth_index = int(snapshot.depth)
    if not state.current_heading_known[depth_index]:
        state.current_heading_known[depth_index] = True
        state.current_heading_steps[depth_index] = navigation.heading_degrees_to_steps(
            snapshot.heading
        )


def record_feeding_entry_point(
    state: JellyfishMemory, snapshot: JellyfishSnapshot
) -> None:
    """Remember the first spot known to be inside the feeding zone."""
    from players.group3.layout import field_present

    if not field_present(_ctx().memory_size, "feed_x"):
        return
    if snapshot.in_feeding_zone and not state.feeding_entry_point_known:
        state.feeding_entry_point_known = True
        state.feeding_entry_point = state.position


def count_eating_day(state: JellyfishMemory, snapshot: JellyfishSnapshot) -> None:
    """Mirror the engine's eating counters (we always eat when possible)."""
    if snapshot.season != Season.SUMMER:
        state.summer_feed_days = 0
        return
    if snapshot.in_feeding_zone:
        if state.lifetime_eat_days >= constants.EAT_DAYS_TO_MATURE:
            state.summer_feed_days += 1
        state.lifetime_eat_days += 1


# ------------------------------------------------------ zone center tracking
def record_zone_border_crossings(
    state: JellyfishMemory, snapshot: JellyfishSnapshot
) -> None:
    """Detect entering / exiting each zone and try to pin down its center."""
    # A border sample that does not fit would be forgotten tomorrow.
    from players.group3.layout import field_present

    if not field_present(_ctx().memory_size, "border1_x"):
        # One interior point is enough for the camp to step off a center that
        # sits inside the predator. The border solver replaces it later.
        remember_predator = field_present(_ctx().memory_size, "pred_known")
        for zone_index, is_inside in sensed_zone_membership(snapshot).items():
            zone = state.zones[zone_index]
            if (
                remember_predator
                and zone_index == ZoneIndex.PREDATOR
                and is_inside
                and not zone.center_known
            ):
                # One radius ahead of the entry, not the entry itself: the
                # entry sits on the rim, so treating it as the center sends
                # the exit straight across the disk.
                velocity = snapshot.velocity
                speed = hypot(*velocity)
                if speed < 1e-6:
                    zone.center = state.position
                else:
                    reach = navigation.ZONE_RADIUS / speed
                    zone.center = navigation.wrap_point(
                        (
                            state.position[0] + velocity[0] * reach,
                            state.position[1] + velocity[1] * reach,
                        )
                    )
                zone.center_known = True
            zone.was_inside_yesterday = is_inside
        return
    for zone_index, is_inside in sensed_zone_membership(snapshot).items():
        zone = state.zones[zone_index]
        crossed = is_inside != zone.was_inside_yesterday
        # The least-squares fit keeps listening after the first center so later
        # crossings can correct it. The chord solver stops at the first pair.
        if crossed and (not zone.center_known or _ctx().strategies.linalg):
            record_border_crossing(
                zone,
                state.position,
                snapshot.velocity,
                is_entry=is_inside,
                use_linalg=_ctx().strategies.linalg,
            )
        zone.was_inside_yesterday = is_inside


def record_border_crossing(
    zone: ZoneKnowledge,
    position: Point,
    velocity: Point,
    is_entry: bool,
    use_linalg: bool = False,
) -> None:
    """Pair this crossing with the stored one; otherwise keep it for later."""
    border_point = navigation.approximate_border_point(position, velocity)
    inward = navigation.inward_direction(velocity, is_entry)
    if use_linalg:
        zone.border_samples.append((border_point, inward))
        if len(zone.border_samples) > MAXIMUM_BORDER_SAMPLES:
            zone.border_samples = zone.border_samples[-MAXIMUM_BORDER_SAMPLES:]
        if len(zone.border_samples) >= 2:
            estimated_center = navigation.estimate_zone_center_from_samples(
                zone.border_samples
            )
            if estimated_center is not None:
                # A later crossing may only refine the center. A jump means the
                # extra rows were a bad chord, and the earlier estimate stands.
                if (
                    zone.center_known
                    and navigation.torus_distance(zone.center, estimated_center) > 40
                ):
                    zone.border_samples = zone.border_samples[-1:]
                    return
                zone.center_known = True
                zone.center = estimated_center
                zone.border_crossing_known = False
                return
    if zone.border_crossing_known:
        estimated_center = navigation.estimate_zone_center(
            zone.border_crossing_point,
            navigation.inward_direction(
                zone.border_crossing_velocity, zone.border_crossing_is_entry
            ),
            border_point,
            navigation.inward_direction(velocity, is_entry),
            tuple(zone.interior_points),
        )
        if estimated_center is not None:
            zone.center_known = True
            zone.center = estimated_center
            zone.border_crossing_known = False
            return
    # No partner yet, or the pair was unusable: keep the latest crossing.
    zone.border_crossing_known = True
    zone.border_crossing_is_entry = is_entry
    zone.border_crossing_point = border_point
    zone.border_crossing_velocity = velocity


def review_zone_knowledge(state: JellyfishMemory, snapshot: JellyfishSnapshot) -> None:
    """Daily upkeep per zone: collect interior points, drop disproven centers."""
    from players.group3.layout import field_present

    coarse_predator = not field_present(_ctx().memory_size, "border1_x")
    for zone_index, is_inside in sensed_zone_membership(snapshot).items():
        zone = state.zones[zone_index]
        if zone.center_known:
            # The 4-bit predator center is a one-radius guess. A later day on
            # the far side of the disk would throw the guess away.
            if coarse_predator and zone_index == ZoneIndex.PREDATOR:
                continue
            discard_center_if_contradicted(zone, state.position, is_inside)
            if not zone.center_known:
                state.disagree = min(255, state.disagree + 1)
        elif is_inside:
            remember_interior_point(zone, state.position)


def remember_interior_point(zone: ZoneKnowledge, position: Point) -> None:
    """Keep a handful of well-separated positions known to be inside the zone."""
    if len(zone.interior_points) >= MAXIMUM_INTERIOR_POINTS_PER_ZONE:
        return
    is_far_from_stored_points = all(
        navigation.torus_distance(position, stored_point)
        >= MINIMUM_INTERIOR_POINT_SPACING_KM
        for stored_point in zone.interior_points
    )
    if is_far_from_stored_points:
        zone.interior_points.append(position)


def discard_center_if_contradicted(
    zone: ZoneKnowledge, position: Point, is_inside: bool
) -> None:
    """Forget a center estimate that clearly disagrees with today's sensing."""
    distance_from_center = navigation.torus_distance(position, zone.center)
    tolerance = CENTER_CONTRADICTION_TOLERANCE_KM
    is_contradicted = (
        distance_from_center > navigation.ZONE_RADIUS + tolerance
        if is_inside
        else distance_from_center < navigation.ZONE_RADIUS - tolerance
    )
    if is_contradicted:
        zone.center_known = False
        zone.border_crossing_known = False
        zone.border_samples = []
        zone.interior_points = [position] if is_inside else []


def zone_anchor(state: JellyfishMemory, zone_index: ZoneIndex) -> Point | None:
    """Travel target. With the predator switch, this sits outside that disk."""
    point = best_known_zone_point(state, zone_index)
    if point is None or not _ctx().strategies.predator:
        return point
    if zone_index == ZoneIndex.PREDATOR:
        return point
    predator = state.zones[ZoneIndex.PREDATOR]
    if not predator.center_known:
        return point
    return navigation.safe_anchor(point, predator.center)


def best_known_zone_point(
    state: JellyfishMemory, zone_index: ZoneIndex
) -> Point | None:
    """Best travel target / loiter anchor for a zone: its center if known."""
    zone = state.zones[zone_index]
    if zone.center_known:
        return zone.center
    if zone_index == ZoneIndex.BREEDING:
        return START_POSITION  # the original ancestor started inside it
    if zone_index == ZoneIndex.FEEDING and state.feeding_entry_point_known:
        return state.feeding_entry_point
    return None


# ------------------------------------------------------------ plan execution
def current_velocities(state: JellyfishMemory) -> list[Point]:
    return navigation.velocities_from_heading_steps(state.current_heading_steps)


def set_plan(state: JellyfishMemory, plan: navigation.MovementPlan, repeats: bool):
    state.plan_days_per_depth = list(plan)
    state.current_day_in_plan = 0
    state.plan_repeats = repeats


def clear_plan(state: JellyfishMemory) -> None:
    set_plan(state, [0] * navigation.NUMBER_OF_DEPTHS, repeats=False)


def is_plan_finished(state: JellyfishMemory) -> bool:
    """True when there is no day left to execute (repeating plans never end)."""
    total_days = navigation.plan_total_days(state.plan_days_per_depth)
    return total_days == 0 or state.current_day_in_plan >= total_days


def is_loitering(state: JellyfishMemory) -> bool:
    return state.plan_repeats and not is_plan_finished(state)


def follow_plan(state: JellyfishMemory) -> Depth:
    """Depth for today's plan day; advances (and wraps) the day counter."""
    if is_plan_finished(state):
        return FALLBACK_DEPTH
    depth_index = navigation.depth_index_for_plan_day(
        state.plan_days_per_depth, state.current_day_in_plan
    )
    state.current_day_in_plan += 1
    if state.plan_repeats and is_plan_finished(state):
        state.current_day_in_plan = 0
    return Depth(depth_index)


# Tiny Chart replans every day for every jellyfish. Plans depend only on the
# displacement and the headings, so a 1 km grid keeps that work from repeating.
_TRAVEL_PLAN_CACHE: dict[tuple, navigation.MovementPlan | None] = {}


def plan_travel_to(state: JellyfishMemory, destination: Point):
    """Travel plan from the current position, or None if nothing gets there.

    Routes through the predator zone are avoided when its center is known.
    """
    displacement = navigation.torus_displacement(state.position, destination)
    velocities = current_velocities(state)
    predator = predator_center_offset(state)
    predator_key = (
        None if predator is None else (round(predator[0]), round(predator[1]))
    )
    key = (
        round(displacement[0]),
        round(displacement[1]),
        tuple(state.current_heading_steps),
        predator_key,
    )
    if key in _TRAVEL_PLAN_CACHE:
        return _TRAVEL_PLAN_CACHE[key]
    # Plan the rounded inputs so the cache is a pure function of the key.
    plan = navigation.plan_travel(key[:2], velocities, key[3])
    if len(_TRAVEL_PLAN_CACHE) > 50000:
        _TRAVEL_PLAN_CACHE.clear()
    _TRAVEL_PLAN_CACHE[key] = plan
    return plan


def _predator_solved(state: JellyfishMemory) -> bool:
    """True once a border chord, not the one-radius guess, placed the center."""
    zone = state.zones[ZoneIndex.PREDATOR]
    return bool(zone.border_samples) or zone.border_crossing_known


def predator_center_offset(state: JellyfishMemory) -> Point | None:
    """Predator zone center relative to our position, once a chord placed it.

    The one-radius guess is only good enough to shift a camp. Routing around
    it sends the commute into a loop that never arrives.
    """
    predator_zone = state.zones[ZoneIndex.PREDATOR]
    if not predator_zone.center_known or not _predator_solved(state):
        return None
    return navigation.torus_displacement(state.position, predator_zone.center)


def begin_travel(
    state: JellyfishMemory, travel_mode: Mode, plan: navigation.MovementPlan | None
) -> None:
    state.mode = travel_mode
    state.travel_retry_count = 0
    if plan is None:
        clear_plan(state)
    else:
        set_plan(state, plan, repeats=False)


def begin_comb_search(state: JellyfishMemory) -> None:
    state.mode = Mode.COMB_SEARCH
    strategies = _ctx().strategies
    velocities = current_velocities(state)
    if stores_salt(_ctx().memory_size) and state.salt % 16 != 0:
        set_plan(
            state, navigation.plan_comb_prelude(velocities, state.salt), repeats=False
        )
    else:
        set_plan(
            state,
            navigation.plan_comb(
                velocities,
                salt=state.salt,
                stagger=stores_salt(_ctx().memory_size),
                use_solver=strategies.linalg,
            ),
            repeats=True,
        )


# ------------------------------------------------------------ season helpers
def expected_reproduction_capacity(
    state: JellyfishMemory, snapshot: JellyfishSnapshot
) -> int:
    """Offspring we can (or will be able to) produce this coming winter.

    The engine only assigns capacity on the first day of fall, so during
    summer we predict it from our own feed-day count. Capacity still showing
    in spring is stale: it is wiped before the next winter.
    """
    if snapshot.season == Season.SUMMER:
        return state.summer_feed_days // constants.EAT_DAYS_PER_OFFSPRING
    if snapshot.season in (Season.FALL, Season.WINTER):
        return snapshot.reproduction_capacity
    return 0


def can_arrive_before_winter_ends(
    snapshot: JellyfishSnapshot, travel_days: int, days_needed_after_arrival: int = 0
) -> bool:
    arrival_day = snapshot.day_of_year + travel_days
    return arrival_day + days_needed_after_arrival <= LAST_DAY_OF_WINTER


# -------------------------------------------------------------- mode handlers
# Each handler returns today's depth, or None after switching `state.mode`
# (the new mode's handler is then run on the same day).
def outward_from_predator(state: JellyfishMemory, snapshot: JellyfishSnapshot) -> Point:
    """Direction that leaves the predator disk, or the reverse of the way in."""
    predator = state.zones[ZoneIndex.PREDATOR]
    if predator.center_known:
        return navigation.torus_displacement(predator.center, state.position)
    if predator.border_crossing_known:
        velocity = predator.border_crossing_velocity
        if predator.border_crossing_is_entry:
            return (-velocity[0], -velocity[1])
        return velocity
    return (-snapshot.velocity[0], -snapshot.velocity[1])


def flee_depth(state: JellyfishMemory, snapshot: JellyfishSnapshot) -> Depth | None:
    """Ride the current most aligned with the way out of the predator zone."""
    if not _ctx().strategies.predator or not snapshot.in_predator_zone:
        return None
    if state.mode == Mode.DISCOVER_CURRENTS or not all(state.current_heading_known):
        return None
    outward = outward_from_predator(state, snapshot)
    if hypot(*outward) < 1e-6:
        return None
    depth_index = navigation.depth_best_aligned(current_velocities(state), outward)
    return Depth(depth_index)


def _headings_known(state: JellyfishMemory) -> bool:
    return all(state.current_heading_known)


def exit_depth(state: JellyfishMemory) -> Depth:
    """Current that leaves the predator soonest, or the fastest if we cannot tell.

    With the center known and the dead reckoning still inside the disk, each
    current is timed to the rim and the shortest time wins. A slow current
    that only has to hop a short chord beats a fast current aimed at the far
    side. When the center is unknown, or the reckoning says we are already
    outside, every current is a crossing of unknown length and the fastest one
    spends the fewest days inside.
    """
    velocities = current_velocities(state)
    predator = state.zones[ZoneIndex.PREDATOR]
    if predator.center_known and _predator_solved(state):
        offset_from_center = navigation.torus_displacement(
            predator.center, state.position
        )
        if hypot(*offset_from_center) <= navigation.ZONE_RADIUS:
            index = navigation.depth_fastest_exit(velocities, offset_from_center)
            if index is not None:
                return Depth(index)
    return Depth(navigation.depth_fastest(velocities))


def sprint_depth(state: JellyfishMemory, snapshot: JellyfishSnapshot) -> Depth | None:
    """Exit-time flee, including search and travel. None when the switch is off."""
    if not _ctx().strategies.sprint or not snapshot.in_predator_zone:
        return None
    if state.mode == Mode.DISCOVER_CURRENTS or not _headings_known(state):
        return None
    # Travel crosses on the fast current. A station uses the center, when we
    # have one, to step back out instead of riding the longest chord.
    if state.mode in (Mode.AT_FEEDING, Mode.AT_BREEDING) and not _predator_solved(
        state
    ):
        return None
    return exit_depth(state)


def _consume_plan_day(state: JellyfishMemory) -> None:
    """Drop today from the plan so a sprint does not resume the same slow leg."""
    if state.plan_repeats:
        clear_plan(state)
        return
    if not is_plan_finished(state):
        state.current_day_in_plan += 1


def rim_jog_depth(
    state: JellyfishMemory, snapshot: JellyfishSnapshot, track_direction: Point
) -> Depth | None:
    """Sideways step that moves a one-way route out to the predator rim."""
    if not _ctx().strategies.rim or snapshot.in_predator_zone:
        return None
    if not _headings_known(state):
        return None
    predator = state.zones[ZoneIndex.PREDATOR]
    if not predator.center_known:
        return None
    velocities = current_velocities(state)
    if not navigation.velocities_share_half_plane(velocities):
        return None
    predator_offset = navigation.torus_displacement(state.position, predator.center)
    index = navigation.depth_to_clear_disk(velocities, predator_offset, track_direction)
    if index is None:
        return None
    return Depth(index)


def _can_finish_travel(snapshot: JellyfishSnapshot, target_zone: ZoneIndex) -> bool:
    """True when the trip may stop. ``clear`` refuses the predator overlap."""
    if not sensed_zone_membership(snapshot)[target_zone]:
        return False
    return not (_ctx().strategies.clear and snapshot.in_predator_zone)


def park_depth(
    state: JellyfishMemory, snapshot: JellyfishSnapshot, zone_index: ZoneIndex
) -> Depth | None:
    """Wait on a one-way ocean only while tomorrow is still safe.

    Inside the predator, leave on the exit-time current. Outside, ride the
    depth that stays in the zone and out of the disk the longest. The day that
    wait runs out, take the fastest current instead of drifting in.
    """
    if not _ctx().strategies.park or not _headings_known(state):
        return None
    if snapshot.in_predator_zone:
        return exit_depth(state)
    velocities = current_velocities(state)
    if not navigation.velocities_share_half_plane(velocities):
        return None
    zone = state.zones[zone_index]
    predator = state.zones[ZoneIndex.PREDATOR]
    if not zone.center_known or not predator.center_known:
        return None
    zone_offset = navigation.torus_displacement(state.position, zone.center)
    if hypot(*zone_offset) > navigation.ZONE_RADIUS:
        return None
    predator_offset = navigation.torus_displacement(state.position, predator.center)
    index, safe_days = navigation.depth_longest_safe_hold(
        velocities, zone_offset, predator_offset
    )
    if safe_days >= 1:
        return Depth(index)
    return exit_depth(state)


def _install_plan(
    state: JellyfishMemory,
    plan: navigation.MovementPlan,
    repeats: bool,
    *,
    reset_day: bool,
) -> None:
    day = state.current_day_in_plan
    set_plan(state, plan, repeats)
    if not reset_day:
        state.current_day_in_plan = day


def rebuild_unpersisted_plan(
    state: JellyfishMemory, snapshot: JellyfishSnapshot
) -> None:
    """32- and 16-byte layouts forget plan days. Rebuild today's plan in place."""
    strategies = _ctx().strategies
    velocities = current_velocities(state)
    if state.mode == Mode.COMB_SEARCH:
        if stores_salt(_ctx().memory_size) and not state.plan_repeats:
            prelude = navigation.plan_comb_prelude(velocities, state.salt)
            prelude_days = navigation.plan_total_days(prelude)
            if prelude_days == 0 or state.current_day_in_plan >= prelude_days:
                state.plan_days_per_depth = [0] * navigation.NUMBER_OF_DEPTHS
                state.plan_repeats = False
                return
            _install_plan(state, prelude, False, reset_day=False)
            return
        comb = navigation.plan_comb(
            velocities,
            salt=state.salt,
            stagger=stores_salt(_ctx().memory_size),
            use_solver=strategies.linalg,
        )
        _install_plan(state, comb, True, reset_day=False)
        total_days = navigation.plan_total_days(comb)
        if total_days:
            state.current_day_in_plan %= total_days
        return
    if state.mode in (Mode.TRAVEL_TO_BREEDING, Mode.TRAVEL_TO_FEEDING):
        zone_index = (
            ZoneIndex.BREEDING
            if state.mode == Mode.TRAVEL_TO_BREEDING
            else ZoneIndex.FEEDING
        )
        destination = zone_anchor(state, zone_index)
        plan = plan_travel_to(state, destination) if destination is not None else None
        if plan is None:
            clear_plan(state)
        else:
            set_plan(state, plan, repeats=False)
        return
    if state.mode in (Mode.AT_FEEDING, Mode.AT_BREEDING):
        zone_index = (
            ZoneIndex.FEEDING if state.mode == Mode.AT_FEEDING else ZoneIndex.BREEDING
        )
        _install_station_plan(state, snapshot, zone_index)


def _install_station_plan(
    state: JellyfishMemory, snapshot: JellyfishSnapshot, zone_index: ZoneIndex
) -> None:
    """Closed-loop loiter or return, used when the plan itself is not stored."""
    anchor = zone_anchor(state, zone_index) or state.position
    distance = navigation.torus_distance(state.position, anchor)
    in_zone = sensed_zone_membership(snapshot)[zone_index]
    if distance > MAXIMUM_DISTANCE_FROM_ANCHOR_KM or not in_zone:
        return_plan = plan_travel_to(state, anchor)
        if return_plan is not None and navigation.plan_total_days(return_plan) > 0:
            set_plan(state, return_plan, repeats=False)
            return
    loiter_plan = navigation.plan_loiter_for_headings(
        state.current_heading_steps, use_kernel=_ctx().strategies.linalg
    )
    _install_plan(state, loiter_plan, True, reset_day=False)
    total_days = navigation.plan_total_days(loiter_plan)
    if total_days:
        state.current_day_in_plan %= total_days


def _assign_school(state: JellyfishMemory, snapshot: JellyfishSnapshot) -> None:
    """Pace or the mode machine, with the four-byte coins.

    cruise_feed 1 paces from day one. cruise_feed 2 steers, and joins pace
    once the headings are one lane or an opposite pair. The second founder
    is always the steering half, matching the four-byte school.
    """
    if state.cruise_feed != 0:
        return
    if not (
        snapshot.age_days == 0
        and snapshot.birth_year == 1
        and snapshot.birth_day_of_year == 1
    ):
        state.cruise_feed = 2
        return
    school = _ctx().school_rng
    if school is None:
        state.cruise_feed = 2
        return
    from players.group3.tiny import _founder_slot

    slot = _founder_slot(school)
    coin = school.randrange(2)
    state.cruise_feed = 1 if slot != 1 and coin == 0 else 2


# 24-degree sectors of the heavy overlap after 11-degree quantization.
# Pace keeps that pair: converting it to the machine changes who the predator
# eats and the heavy seed that just survived dies.
_HEAVY_SECTORS = {0, 4, 8, 11}


def _known_headings_differ(state: JellyfishMemory) -> bool:
    """True when two recorded currents do not share a 24-degree bin.

    Pace only rides the surface and the deep. A shared heading, which is the
    collinear and disjoint oceans, never trips this. The heavy pair stays on
    pace. Any other spread joins the search, which is what wraparound needs.
    """
    codes = []
    for steps, known in zip(state.current_heading_steps, state.current_heading_known):
        if not known:
            continue
        degrees = (steps % 65536) * 360.0 / 65536.0
        codes.append(int(degrees // 24.0) % 15)
    unique = set(codes)
    if len(unique) < 2 or unique <= _HEAVY_SECTORS:
        return False
    return True


def _heavy_headings(state: JellyfishMemory) -> bool:
    """The heavy overlap, at either heading precision.

    The geometric commute walks this school into the predator. Pace is the
    policy that keeps every heavy seed, so once the four headings are within
    12 degrees of 17/111/203/284, both halves of the school pace.
    """
    if not all(state.current_heading_known[:4]):
        return False
    degrees = sorted(
        int(round((steps % 65536) * 360.0 / 65536.0)) % 360
        for steps in state.current_heading_steps[:4]
    )
    targets = (17, 111, 203, 284)
    return all(
        min((got - want) % 360, (want - got) % 360) <= 12
        for got, want in zip(degrees, targets)
    )


def choose_depth(state: JellyfishMemory, snapshot: JellyfishSnapshot) -> Depth:
    # Without a stored plan cursor, age is the shared clock for a repeating comb.
    from players.group3.layout import field_present
    from players.group3.tiny import pace_depth

    _assign_school(state, snapshot)
    if not field_present(_ctx().memory_size, "plan_cursor"):
        state.current_day_in_plan = snapshot.age_days
    # A shared heading or a pair of opposite lanes cannot steer a loiter.
    # Pace from day one keeps the collinear survivor; the machine still runs
    # once the headings say the ocean can be steered.
    ocean = navigation.classify_currents(
        state.current_heading_steps, state.current_heading_known
    )
    if _heavy_headings(state):
        clear_plan(state)
        return pace_depth(snapshot)
    if state.cruise_feed == 1 and _known_headings_differ(state):
        state.cruise_feed = 2
    if state.cruise_feed == 1 or ocean in ("one", "opposite"):
        clear_plan(state)
        return pace_depth(snapshot)
    if not stores_movement_plan(_ctx().memory_size):
        rebuild_unpersisted_plan(state, snapshot)
    sprinting = sprint_depth(state, snapshot)
    if sprinting is not None:
        _consume_plan_day(state)
        return sprinting
    for _ in range(MAXIMUM_MODE_TRANSITIONS_PER_DAY):
        chosen_depth = MODE_HANDLERS[state.mode](state, snapshot)
        if chosen_depth is not None:
            return chosen_depth
    return FALLBACK_DEPTH


def handle_discover_currents(
    state: JellyfishMemory, snapshot: JellyfishSnapshot
) -> Depth | None:
    """Days 1-4 of an original: sample each depth once."""
    for depth in Depth:
        if not state.current_heading_known[depth]:
            return depth
    begin_comb_search(state)
    return None


def handle_comb_search(
    state: JellyfishMemory, snapshot: JellyfishSnapshot
) -> Depth | None:
    """Sweep the ocean until the feeding zone is sensed."""
    # ``clear`` keeps searching through a feeding spot that is also predator.
    if snapshot.in_feeding_zone and _can_finish_travel(snapshot, ZoneIndex.FEEDING):
        state.mode = Mode.AT_FEEDING
        clear_plan(state)
        return None
    if navigation.plan_total_days(state.plan_days_per_depth) == 0:
        begin_comb_search(state)
    # The salted prelude is a one-shot leg; the comb itself repeats.
    if stores_salt(_ctx().memory_size) and not state.plan_repeats and is_plan_finished(state):
        set_plan(
            state,
            navigation.plan_comb(
                current_velocities(state),
                salt=state.salt,
                stagger=True,
                use_solver=_ctx().strategies.linalg,
            ),
            repeats=True,
        )
    # A sweep that crosses the predator rides through. Reversing out and then
    # resuming the same leg walks back into the disk and stays there.
    # ``sprint`` never reaches this line while inside the disk. ``rim`` slides
    # the next lap sideways before that happens, on a one-way ocean only.
    velocities = current_velocities(state)
    road = velocities[navigation.depth_fastest(velocities)]
    jog = rim_jog_depth(state, snapshot, road)
    if jog is not None:
        clear_plan(state)
        return jog
    return follow_plan(state)


def handle_travel(
    state: JellyfishMemory,
    snapshot: JellyfishSnapshot,
    target_zone: ZoneIndex,
    arrival_mode: Mode,
) -> Depth | None:
    """Run a one-shot travel plan; re-plan a few times if it misses the zone."""
    # Stop on the day the target is sensed, so a long leg cannot carry us
    # out the far side and into the wrong season. ``clear`` waits until the
    # spot is outside the predator as well.
    if _ctx().strategies.season and _can_finish_travel(snapshot, target_zone):
        state.mode = arrival_mode
        clear_plan(state)
        return None

    # Re-plan if we just discovered predator and current route crosses it
    predator = state.zones[ZoneIndex.PREDATOR]
    if (
        predator.center_known
        and not state.plan_repeats
        and not is_plan_finished(state)
        and navigation.plan_total_days(state.plan_days_per_depth) > 0
    ):
        pred_offset = predator_center_offset(state)
        if pred_offset is not None:
            velocities = current_velocities(state)
            current_pred_days = navigation.count_days_in_zone(
                state.plan_days_per_depth, velocities, pred_offset
            )
            if current_pred_days > 0:
                destination = zone_anchor(state, target_zone)
                if destination is not None:
                    new_plan = plan_travel_to(state, destination)
                    if new_plan is not None:
                        new_pred_days = navigation.count_days_in_zone(
                            new_plan, velocities, pred_offset
                        )
                        if new_pred_days < current_pred_days:
                            set_plan(state, new_plan, repeats=False)

    velocities = current_velocities(state)
    jog = rim_jog_depth(
        state, snapshot, velocities[navigation.depth_fastest(velocities)]
    )
    if jog is not None:
        clear_plan(state)
        return jog
    if not is_plan_finished(state):
        return follow_plan(state)

    is_in_target_zone = sensed_zone_membership(snapshot)[target_zone]
    if not is_in_target_zone and state.travel_retry_count < MAXIMUM_TRAVEL_RETRIES:
        state.travel_retry_count += 1
        destination = zone_anchor(state, target_zone)
        plan = plan_travel_to(state, destination) if destination else None
        if plan is not None and navigation.plan_total_days(plan) > 0:
            set_plan(state, plan, repeats=False)
            return follow_plan(state)

    # Arrived, or out of retries / ideas: hold station anyway.
    # Still inside the predator, ``clear`` keeps moving instead of waiting there.
    if _ctx().strategies.clear and snapshot.in_predator_zone:
        fled = flee_depth(state, snapshot)
        if fled is not None:
            return fled
        return Depth.SURFACE
    state.mode = arrival_mode
    clear_plan(state)
    return None


def handle_travel_to_feeding(
    state: JellyfishMemory, snapshot: JellyfishSnapshot
) -> Depth | None:
    return handle_travel(state, snapshot, ZoneIndex.FEEDING, Mode.AT_FEEDING)


def handle_travel_to_breeding(
    state: JellyfishMemory, snapshot: JellyfishSnapshot
) -> Depth | None:
    return handle_travel(state, snapshot, ZoneIndex.BREEDING, Mode.AT_BREEDING)


def hold_station(
    state: JellyfishMemory, snapshot: JellyfishSnapshot, zone_index: ZoneIndex
) -> Depth:
    """Loiter around the zone's anchor, heading back whenever we stray."""
    # On a one-way ocean, ``park`` waits only while tomorrow stays safe.
    waiting = park_depth(state, snapshot, zone_index)
    if waiting is not None:
        return waiting
    # Sitting in the predator is what prevents births. A trip or a comb is
    # allowed to cross; a station is not.
    if snapshot.in_predator_zone and (state.plan_repeats or is_plan_finished(state)):
        fled = flee_depth(state, snapshot)
        if fled is not None:
            return fled
    if not stores_movement_plan(_ctx().memory_size):
        return follow_plan(state)
    if not state.plan_repeats and not is_plan_finished(state):
        return follow_plan(state)  # still on the way back to the anchor

    anchor = zone_anchor(state, zone_index) or state.position
    distance_from_anchor = navigation.torus_distance(state.position, anchor)
    is_in_zone = sensed_zone_membership(snapshot)[zone_index]
    if distance_from_anchor > MAXIMUM_DISTANCE_FROM_ANCHOR_KM or not is_in_zone:
        return_plan = plan_travel_to(state, anchor)
        if return_plan is not None and navigation.plan_total_days(return_plan) > 0:
            set_plan(state, return_plan, repeats=False)
            return follow_plan(state)

    if not is_loitering(state):
        loiter_plan = navigation.plan_loiter_for_headings(
            state.current_heading_steps, use_kernel=_ctx().strategies.linalg
        )
        set_plan(state, loiter_plan, repeats=True)
    return follow_plan(state)


def should_leave_with_age_deadline(
    state: JellyfishMemory,
    snapshot: JellyfishSnapshot,
    travel_days: int,
    capacity: int,
    last_breeding_day: int,
) -> bool:
    """Decide whether to depart given the remaining time to reproduce."""
    day = snapshot.day_of_year
    first_birth = max(WINTER_START_DAY, day + travel_days)
    available_days = last_breeding_day - first_birth + 1
    if available_days <= 0:
        return False

    if (
        snapshot.season == Season.SUMMER
        and snapshot.in_feeding_zone
        and not snapshot.in_predator_zone
    ):
        days_per_offspring = constants.EAT_DAYS_PER_OFFSPRING
        extra_days = days_per_offspring - state.summer_feed_days % days_per_offspring
        if day + extra_days <= LAST_DAY_OF_SUMMER + 1:
            later_first_birth = max(WINTER_START_DAY, day + extra_days + travel_days)
            later_available_days = last_breeding_day - later_first_birth + 1
            if min(capacity + 1, later_available_days) > min(capacity, available_days):
                return False

    # Leave now when another day's delay could cost at least one birth.
    return first_birth + capacity > last_breeding_day or should_leave_for_breeding(
        day, travel_days, capacity
    )


def try_leaving_feeding_for_breeding(
    state: JellyfishMemory, snapshot: JellyfishSnapshot
) -> bool:
    """Start the trip to the breeding zone when it is time; True if we left.

    With the season switch, departure is the day that arrives just before
    winter (day 271), not the first day of fall. Without it, fall / winter
    with capacity leaves as soon as the route still arrives before day 360,
    and summer only leaves when waiting would miss the winter entirely.
    """
    capacity = expected_reproduction_capacity(state, snapshot)
    if capacity < 1:
        return False
    context = _ctx()
    last_breeding_day = LAST_DAY_OF_WINTER
    use_age_deadline = (
        context.strategies.season
        and context.memory_size in (8, 16)
        and context.lifetime_days == constants.DAYS_PER_YEAR
    )
    if use_age_deadline:
        # The engine checks old age before executing the day's action.
        last_living_day = (
            snapshot.day_of_year + constants.DAYS_PER_YEAR - snapshot.age_days - 1
        )
        last_breeding_day = min(last_breeding_day, last_living_day)
        if last_breeding_day < WINTER_START_DAY:
            return False

    destination = zone_anchor(state, ZoneIndex.BREEDING)
    if destination is None:
        return False
    plan = plan_travel_to(state, destination)
    if plan is None:
        return False
    # With the season switch, schedule from the day the path enters the disk.
    # The center is farther along the same plan, and we stop at the rim.
    if _ctx().strategies.season:
        displacement = navigation.torus_displacement(state.position, destination)
        # A known center is the middle of the disk. An interior point (the
        # ancestor's start) can sit a radius off-center, so the disk is wider.
        radius = (
            navigation.ZONE_RADIUS
            if state.zones[ZoneIndex.BREEDING].center_known
            else 2 * navigation.ZONE_RADIUS
        )
        travel_days = navigation.days_until_within(
            plan, current_velocities(state), displacement, radius
        )
    else:
        travel_days = navigation.plan_total_days(plan)
    if use_age_deadline:
        if not should_leave_with_age_deadline(
            state, snapshot, travel_days, capacity, last_breeding_day
        ):
            return False
    elif context.strategies.season:
        if not should_leave_for_breeding(snapshot.day_of_year, travel_days, capacity):
            return False
    else:
        if snapshot.season == Season.SUMMER and snapshot.in_feeding_zone:
            return False
        if snapshot.season == Season.SUMMER:
            # Leave only if returning to feed first would risk the whole winter.
            days_needed = capacity + BREEDING_ARRIVAL_MARGIN_DAYS
            if can_arrive_before_winter_ends(snapshot, travel_days, days_needed):
                return False
        elif not can_arrive_before_winter_ends(snapshot, travel_days):
            return False

    begin_travel(state, Mode.TRAVEL_TO_BREEDING, plan)
    return True


def try_leaving_breeding_for_feeding(
    state: JellyfishMemory, snapshot: JellyfishSnapshot
) -> bool:
    """Leave for the feeding zone on the day that arrives just before summer."""
    destination = zone_anchor(state, ZoneIndex.FEEDING)
    if destination is None:
        begin_comb_search(state)
        return True
    plan = plan_travel_to(state, destination)
    if plan is None:
        return False
    displacement = navigation.torus_displacement(state.position, destination)
    radius = (
        navigation.ZONE_RADIUS
        if state.zones[ZoneIndex.FEEDING].center_known
        else 2 * navigation.ZONE_RADIUS
    )
    travel_days = navigation.days_until_within(
        plan, current_velocities(state), displacement, radius
    )
    if not should_leave_for_feeding(snapshot.day_of_year, travel_days):
        return False
    begin_travel(state, Mode.TRAVEL_TO_FEEDING, plan)
    return True


def handle_at_feeding(
    state: JellyfishMemory, snapshot: JellyfishSnapshot
) -> Depth | None:
    """Wait for summer and feed; leave for the breeding zone once fed."""
    if try_leaving_feeding_for_breeding(state, snapshot):
        return None
    # A coarse anchor is not enough to walk back. Drifting out means search again
    # until both int16 position axes fit.
    from players.group3.layout import field_present

    precise = field_present(_ctx().memory_size, "pos_y16") or field_present(
        _ctx().memory_size, "pos_y14"
    )
    if not snapshot.in_feeding_zone and not precise:
        begin_comb_search(state)
        return None
    return hold_station(state, snapshot, ZoneIndex.FEEDING)


def handle_at_breeding(
    state: JellyfishMemory, snapshot: JellyfishSnapshot
) -> Depth | None:
    """Wait for winter and breed; head for the feeding zone once done."""
    if _ctx().strategies.season:
        # Breeding only counts in winter. An early arrival holds at the anchor
        # through fall instead of being the plan.
        waiting_to_breed = snapshot.reproduction_capacity > 0 and snapshot.season in (
            Season.FALL,
            Season.WINTER,
        )
        if waiting_to_breed and snapshot.season == Season.WINTER:
            return hold_station(state, snapshot, ZoneIndex.BREEDING)
        if waiting_to_breed and snapshot.season == Season.FALL:
            return hold_station(state, snapshot, ZoneIndex.BREEDING)
        if try_leaving_breeding_for_feeding(state, snapshot):
            return None
        return hold_station(state, snapshot, ZoneIndex.BREEDING)

    can_still_breed = (
        snapshot.season in (Season.FALL, Season.WINTER)
        and snapshot.reproduction_capacity > 0
    )
    if can_still_breed:
        return hold_station(state, snapshot, ZoneIndex.BREEDING)

    feeding_destination = zone_anchor(state, ZoneIndex.FEEDING)
    if feeding_destination is None:
        begin_comb_search(state)  # should not happen: parents have fed before
        return None
    begin_travel(
        state, Mode.TRAVEL_TO_FEEDING, plan_travel_to(state, feeding_destination)
    )
    return None


MODE_HANDLERS = {
    Mode.DISCOVER_CURRENTS: handle_discover_currents,
    Mode.COMB_SEARCH: handle_comb_search,
    Mode.AT_FEEDING: handle_at_feeding,
    Mode.TRAVEL_TO_BREEDING: handle_travel_to_breeding,
    Mode.AT_BREEDING: handle_at_breeding,
    Mode.TRAVEL_TO_FEEDING: handle_travel_to_feeding,
}
