"""Map the torus, feed in summer, and spend capacity at a safe winter nursery.

All observed state and routes live in supplied memory. At least 664 bytes
enable center-candidate maps; smaller budgets use the credited compact policy.
Coordinates are relative to the founder's origin, with north-positive Y.
"""

from math import ceil, cos, radians, sin
from random import Random

from core.action import Action
from core.constants import DAYS_PER_SEASON, DAYS_PER_YEAR
from core.depth import Depth
from core.seasons import Season
from core.snapshot import JellyfishSnapshot
from players.group9 import mapping
from players.group9.compact import CompactPolicy
from players.group9.memory import (
    BREEDING_SEEN,
    CENTER_BREED_X,
    CENTER_BREED_Y,
    CENTER_FEED_X,
    CENTER_FEED_Y,
    CENTER_PRED_X,
    CENTER_PRED_Y,
    CURRENT_KEYS,
    FOOD_SEEN,
    MAPS_INITIALIZED,
    PLAN_BYTES,
    POS_X,
    POS_Y,
    PREDATOR_SEEN,
    REQUIRED_MEMORY,
    ROUTE_MEMORY,
    SEARCH_PHASE_SLOT,
    ZONE_FLAGS,
    FieldOffsets,
    clear_route,
    memory_offsets,
    read_float,
    write_float,
)
from players.group9.navigation import Point, distance, safe_anchor, travel_plan

DEPTHS = tuple(Depth)
OBSERVATION_INTERVAL_DAYS = 5
ZONE_MEMBERSHIP_MASK = 7
CENTER_REPLAN_DISTANCE_KM = 40
PREDATOR_CLEARANCE_KM = 215
PREDATOR_HOLDING_PENALTY = 1000
SEARCH_SWEEP_DAYS = 25
SEARCH_LANE_SPACING_KM = 333
MAXIMUM_SIDEWAYS_DAYS = 60
PACKED_AXIS_BINS = 15
PACKED_AXIS_STEP = 180 // PACKED_AXIS_BINS


def wants_to_breed(snapshot: JellyfishSnapshot) -> bool:
    return (
        snapshot.season in (Season.FALL, Season.WINTER)
        and snapshot.reproduction_capacity > 0
    )


def learn_currents(snapshot: JellyfishSnapshot, offsets: FieldOffsets) -> list[Depth]:
    known_bit = 1 << (int(snapshot.depth) + 1)
    if not snapshot.memory[0] & known_bit:
        write_float(
            snapshot.heading, snapshot.memory, *offsets[CURRENT_KEYS[snapshot.depth]]
        )
        snapshot.memory[0] |= known_bit
    return [depth for depth in DEPTHS if not snapshot.memory[0] & (1 << (depth + 1))]


def current_velocities(
    snapshot: JellyfishSnapshot, offsets: FieldOffsets
) -> list[Point]:
    return [
        (
            depth.speed * sin(radians(read_float(snapshot.memory, *offsets[key]))),
            depth.speed * cos(radians(read_float(snapshot.memory, *offsets[key]))),
        )
        for depth, key in zip(DEPTHS, CURRENT_KEYS)
    ]


def known_predator(snapshot: JellyfishSnapshot, offsets: FieldOffsets) -> Point | None:
    if snapshot.memory[offsets[ZONE_FLAGS][0]] & PREDATOR_SEEN:
        return (
            read_float(snapshot.memory, *offsets[CENTER_PRED_X]),
            read_float(snapshot.memory, *offsets[CENTER_PRED_Y]),
        )
    return None


def remember_first_sightings(
    snapshot: JellyfishSnapshot,
    position: Point,
    offsets: FieldOffsets,
) -> None:
    for inside, bit, x_key, y_key in (
        (snapshot.in_feeding_zone, FOOD_SEEN, CENTER_FEED_X, CENTER_FEED_Y),
        (snapshot.in_breeding_zone, BREEDING_SEEN, CENTER_BREED_X, CENTER_BREED_Y),
    ):
        if inside and not snapshot.memory[0] & bit:
            write_float(position[0], snapshot.memory, *offsets[x_key])
            write_float(position[1], snapshot.memory, *offsets[y_key])
            snapshot.memory[0] |= bit
    flags_offset = offsets[ZONE_FLAGS][0]
    if snapshot.in_predator_zone:
        snapshot.memory[flags_offset] |= PREDATOR_SEEN


def refine_zone_estimates(
    snapshot: JellyfishSnapshot,
    position: Point,
    offsets: FieldOffsets,
) -> None:
    memory = snapshot.memory
    plan_offset = offsets[ROUTE_MEMORY][0]
    maps_offset = plan_offset + PLAN_BYTES
    initializing = not memory[0] & MAPS_INITIALIZED
    if initializing:
        for zone in range(3):
            start = maps_offset + zone * mapping.MAP_BYTES
            memory[start : start + mapping.MAP_BYTES] = bytes([255]) * mapping.MAP_BYTES
        memory[0] |= MAPS_INITIALIZED
    flags_offset = offsets[ZONE_FLAGS][0]
    previous = memory[flags_offset]
    current_flags = (
        int(snapshot.in_breeding_zone)
        | int(snapshot.in_feeding_zone) << 1
        | int(snapshot.in_predator_zone) << 2
    )
    membership_changed = (previous & ZONE_MEMBERSHIP_MASK) != current_flags
    observation_due = snapshot.day_of_year % OBSERVATION_INTERVAL_DAYS == 0
    if initializing or membership_changed or observation_due:
        for zone, (inside, x_key, y_key, known) in enumerate(
            (
                (
                    snapshot.in_feeding_zone,
                    CENTER_FEED_X,
                    CENTER_FEED_Y,
                    bool(memory[0] & FOOD_SEEN),
                ),
                (
                    snapshot.in_breeding_zone,
                    CENTER_BREED_X,
                    CENTER_BREED_Y,
                    bool(memory[0] & BREEDING_SEEN),
                ),
                (
                    snapshot.in_predator_zone,
                    CENTER_PRED_X,
                    CENTER_PRED_Y,
                    bool(previous & PREDATOR_SEEN),
                ),
            )
        ):
            center = mapping.refine_map(
                memory, maps_offset + zone * mapping.MAP_BYTES, position, inside
            )
            if known:
                old = (
                    read_float(memory, *offsets[x_key]),
                    read_float(memory, *offsets[y_key]),
                )
                if distance(old, center) > CENTER_REPLAN_DISTANCE_KM:
                    memory[plan_offset + 2] = memory[plan_offset + 4] = 0
                write_float(center[0], memory, *offsets[x_key])
                write_float(center[1], memory, *offsets[y_key])
    memory[flags_offset] = (previous & ~ZONE_MEMBERSHIP_MASK) | current_flags


def navigate(
    snapshot: JellyfishSnapshot,
    position: Point,
    offsets: FieldOffsets,
    velocities: list[Point],
    predator: Point | None,
    lifetime_days: int,
) -> Depth:
    breeding = wants_to_breed(snapshot)
    x_key, y_key = (
        (CENTER_BREED_X, CENTER_BREED_Y) if breeding else (CENTER_FEED_X, CENTER_FEED_Y)
    )
    center = (
        read_float(snapshot.memory, *offsets[x_key]),
        read_float(snapshot.memory, *offsets[y_key]),
    )
    target = safe_anchor(center, predator)
    memory, plan_offset = snapshot.memory, offsets[ROUTE_MEMORY][0]
    goal = 2 if breeding else 1
    if memory[plan_offset] != goal:
        clear_route(memory, plan_offset, goal)

    in_zone = snapshot.in_breeding_zone if breeding else snapshot.in_feeding_zone
    # Reassess immediately on reaching useful water; do not blindly finish a trip.
    if in_zone:
        memory[plan_offset + 2] = memory[plan_offset + 4] = 0

        def holding_cost(depth):
            tomorrow = (
                position[0] + velocities[depth][0],
                position[1] + velocities[depth][1],
            )
            risk = (
                PREDATOR_HOLDING_PENALTY
                if predator is not None
                and distance(tomorrow, predator) < PREDATOR_CLEARANCE_KM
                else 0
            )
            return distance(tomorrow, target) + risk

        return min(DEPTHS, key=holding_cost)

    if memory[plan_offset + 2] == memory[plan_offset + 4] == 0:
        season_end = DAYS_PER_YEAR if breeding else 2 * DAYS_PER_SEASON
        season_left = (season_end - snapshot.day_of_year) % DAYS_PER_YEAR
        days_left = min(season_left, lifetime_days - snapshot.age_days - 1)
        # Arrive early enough to spend the remaining capacity one birth at a time.
        spawn_days = snapshot.reproduction_capacity - 1 if breeding else 0
        deadline = max(0, days_left - spawn_days)
        plan = travel_plan(position, center, velocities, predator, deadline=deadline)
        if plan is not None:
            memory[plan_offset + 1 : plan_offset + 5] = bytes(plan)
    for depth_slot, remaining_slot in ((1, 2), (3, 4)):
        if memory[plan_offset + remaining_slot]:
            memory[plan_offset + remaining_slot] -= 1
            return DEPTHS[memory[plan_offset + depth_slot]]

    # Parallel currents cannot span a target. Consider longer wrapped rides
    # instead of repeatedly choosing the smallest backward step.
    return min(
        DEPTHS,
        key=lambda depth: min(
            distance(
                (
                    position[0] + days * velocities[depth][0],
                    position[1] + days * velocities[depth][1],
                ),
                target,
            )
            for days in (1, 8, 24, 48)
        ),
    )


def search_depth(
    snapshot: JellyfishSnapshot, velocities: list[Point], phase_slot: int, rng: Random
) -> Depth:
    surface = velocities[0]
    sideways = [abs(surface[0] * vy - surface[1] * vx) / 40 for vx, vy in velocities]
    secondary = max(range(1, 4), key=lambda depth: sideways[depth])
    if sideways[secondary] < 0.1:
        return Depth.SURFACE
    shift_days = min(
        MAXIMUM_SIDEWAYS_DAYS,
        ceil(SEARCH_LANE_SPACING_KM / sideways[secondary]),
    )
    cycle_days = SEARCH_SWEEP_DAYS + shift_days
    if not snapshot.memory[phase_slot]:
        snapshot.memory[phase_slot] = 1 + rng.randrange(cycle_days)
    phase = (
        max(0, snapshot.age_days - 3) + snapshot.memory[phase_slot] - 1
    ) % cycle_days
    return Depth.SURFACE if phase < SEARCH_SWEEP_DAYS else DEPTHS[secondary]


def update_position(snapshot: JellyfishSnapshot, offsets: FieldOffsets) -> Point:
    """Advance the founder-relative position, except on an offspring's first turn."""
    memory = snapshot.memory
    position = (
        read_float(memory, *offsets[POS_X]),
        read_float(memory, *offsets[POS_Y]),
    )
    newborn_first_turn = snapshot.age_days == 1 and (
        snapshot.birth_year,
        snapshot.birth_day_of_year,
    ) != (1, 1)
    if newborn_first_turn:
        plan_offset = offsets[ROUTE_MEMORY][0]
        clear_route(memory, plan_offset)
        memory[plan_offset + SEARCH_PHASE_SLOT] = 0
    elif snapshot.age_days > 0:
        position = (
            (position[0] + snapshot.velocity[0]) % 1000,
            (position[1] - snapshot.velocity[1]) % 1000,
        )
        write_float(position[0], memory, *offsets[POS_X])
        write_float(position[1], memory, *offsets[POS_Y])
    return position


def newborn_should_sleep(snapshot: JellyfishSnapshot) -> bool:
    """Learn Surface and Deep axes in byte 1 and decide whether to wait."""
    memory = snapshot.memory
    if snapshot.depth in (Depth.SURFACE, Depth.DEEP):
        # Use the low four bits for Surface and the high four bits for Deep.
        shift = 0 if snapshot.depth == Depth.SURFACE else 4
        if not (memory[1] & (15 << shift)):
            axis = snapshot.heading % 180
            code = 1 + round(axis / PACKED_AXIS_STEP) % PACKED_AXIS_BINS
            memory[1] |= code << shift

    surface, deep = memory[1] & 15, memory[1] >> 4
    if (
        surface
        and deep
        and snapshot.season is Season.WINTER
        and snapshot.birth_year == snapshot.year
        and snapshot.birth_day_of_year > 3 * DAYS_PER_SEASON
        and not snapshot.in_predator_zone
    ):
        # Directions along the same axis can point the same or opposite ways.
        difference = (surface - deep) * PACKED_AXIS_STEP
        return abs((difference + 90) % 180 - 90) <= 45
    return False


class Player9(CompactPolicy):
    """One stateless policy instance serves every living Group 9 jellyfish."""

    def act(self, snapshot: JellyfishSnapshot) -> Action:
        memory_size = len(snapshot.memory)
        if memory_size < REQUIRED_MEMORY:
            if 2 <= memory_size < 8 and newborn_should_sleep(snapshot):
                return Action(Depth.DEEP)
            return super().act(snapshot)
        memory, offsets = snapshot.memory, memory_offsets(snapshot.memory)
        position = update_position(snapshot, offsets)
        remember_first_sightings(snapshot, position, offsets)
        refine_zone_estimates(snapshot, position, offsets)
        unknown = learn_currents(snapshot, offsets)
        if unknown:
            return Action(unknown[0])
        velocities = current_velocities(snapshot, offsets)
        predator = known_predator(snapshot, offsets)
        if snapshot.in_predator_zone:
            clear_route(memory, offsets[ROUTE_MEMORY][0])
            depth = max(
                DEPTHS,
                key=lambda depth: distance(
                    (
                        position[0] + 3 * velocities[depth][0],
                        position[1] + 3 * velocities[depth][1],
                    ),
                    predator,
                ),
            )
        elif memory[0] & FOOD_SEEN:
            depth = navigate(
                snapshot, position, offsets, velocities, predator, self.lifetime_days
            )
        else:
            depth = search_depth(
                snapshot,
                velocities,
                offsets[ROUTE_MEMORY][0] + SEARCH_PHASE_SLOT,
                self.rng,
            )
        return Action(depth)
