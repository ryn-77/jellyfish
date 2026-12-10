"""16-byte strategy: Food Search + Two-Zone Waypoint Navigation.

16-byte (128-bit) memory layout (inherited by all offspring):
    Throughout life, Strat8B maintains the first 8 bytes:
        memory[0:4] bits 6..0 per byte: SURFACE, SHALLOW, MEDIUM, DEEP headings (0=unknown, 1..127=bin)
        memory[0] bit 7: inside the predator zone on the previous turn
        memory[1] bit 7: feeding waypoint known
        memory[2:4] bit 7 per byte: unused
        memory[4:6] (2 x 8b): estimated x, y on a 256-cell-per-axis torus (origin = founder's spawn)
        memory[6:8] (2 x 8b): coarse x, y at first safe feeding-zone contact

    Before finding food:
        memory[8:13] (36b): one bit per candidate food center on a 6 x 6 grid (1=ruled out)
        Upper 4 bits of memory[12] and memory[13:16]: unused

    After first safe feeding-zone contact:
        memory[8:12] (2 x 16b): estimated x, y, each wrapping at 65536 (little-endian)
        memory[12:14] (2 x 8b): feeding waypoint x, y on the same coarse grid as memory[4:6]
        memory[14:16]: unused

Before finding food, search year-round by comparing how many unexplored candidate
centers each current would pass. After discovery, steer toward the feeding waypoint.
From day 215 onward, fish with offspring capacity steer back to the breeding origin.
Predator escape takes priority. If all four headings lie within about 25 degrees
of one another, use Strat8B's seasonal speed control.
"""

from __future__ import annotations

from struct import Struct

from core.action import Action
from core.constants import OCEAN_SIZE, ZONE_RADIUS
from core.snapshot import JellyfishSnapshot
from players.group1.common import ACTIONS, CELL_8_KM, VELOCITIES_127, route_lp
from players.group1.strat_8B import _FLAG, _HEADING_MASK, Strat8B, _is_one_way

_POSE = Struct("<2H")
_POSE_SCALE = (1 << 16) / OCEAN_SIZE
_POSITION_MASK = (1 << 16) - 1
_SURVEY_CELL_KM = OCEAN_SIZE / 32
_ALL_SURVEY_CELLS = (1 << 36) - 1
_SEARCH_MASK = slice(8, 13)


def _wrap_delta(delta: float) -> float:
    """Return the shortest signed displacement along one axis of the torus (km)."""
    half_ocean = OCEAN_SIZE / 2
    return (delta + half_ocean) % OCEAN_SIZE - half_ocean


def _coverage_masks(radius: float) -> tuple[int, ...]:
    """For each of 32 x 32 survey positions, mark the candidate centers within radius (km)."""
    masks = []
    spacing = OCEAN_SIZE / 6  # Candidate food centers lie on the coarser 6 x 6 grid.
    for fine_y in range(32):
        for fine_x in range(32):
            mask = 0
            for cell_y in range(6):
                for cell_x in range(6):
                    dx = _wrap_delta(cell_x * spacing - fine_x * _SURVEY_CELL_KM)
                    dy = _wrap_delta(cell_y * spacing - fine_y * _SURVEY_CELL_KM)
                    if dx**2 + dy**2 <= radius**2:
                        # One bit per center, six bits per row.
                        mask |= 1 << (cell_y * 6 + cell_x)
            masks.append(mask)
    return tuple(masks)


# Outside food, nearby grid points are unlikely zone centers. Leave a margin
# for the survey grid and drift in the jellyfish's position estimate.
_ABSENT_FOOD = _coverage_masks(ZONE_RADIUS - 40)
_REACHABLE_FOOD = _coverage_masks(175)


def _survey_index(x: float, y: float) -> int:
    """Round x, y (km) to the nearest wrapped position in the coverage table."""
    # Masking with 31 wraps each axis into 0..31 before indexing the row-major table.
    return (round(y / _SURVEY_CELL_KM) & 31) * 32 + (round(x / _SURVEY_CELL_KM) & 31)


def _learned_currents(memory: bytearray) -> tuple[tuple[float, float], ...] | None:
    """Decode the four drift vectors, or return None for unknown or nearly one-way headings."""
    h0, h1, h2, h3 = (value & _HEADING_MASK for value in memory[:4])
    headings = (h0, h1, h2, h3)
    if not all(headings) or _is_one_way(h0, h1, h2, h3):
        return None
    return tuple(
        VELOCITIES_127[layer][heading] for layer, heading in enumerate(headings)
    )


class Strat16B(Strat8B):
    """16-byte policy using a food-search mask until discovery, then a precise position and feeding waypoint."""

    def act(self, snapshot: JellyfishSnapshot) -> Action:
        """Update jellyfish memory in place and choose today's depth action."""
        memory = snapshot.memory
        was_in_predator = bool(memory[0] & _FLAG)
        had_food = bool(memory[1] & _FLAG)
        # On first contact, seed the precise pose before the coarse tracker moves.
        if had_food or (snapshot.in_feeding_zone and not snapshot.in_predator_zone):
            self._update_pose(snapshot, had_food)

        # Strat8B updates the flags and calls our precise waypoint router when a target is known.
        action = super().act(snapshot)
        if memory[1] & _FLAG:
            return action
        return self._search_before_food(snapshot, action, was_in_predator)

    def _search_before_food(
        self, snapshot: JellyfishSnapshot, action: Action, was_in_predator: bool
    ) -> Action:
        """Rule out nearby food centers and compare 12-day sweeps at each depth.

        Switch depths if the best sweep covers at least two more candidate centers
        than the current action. Keep the escape action in predators and on exit.
        """
        memory = snapshot.memory
        if snapshot.in_predator_zone or was_in_predator:
            return action

        x, y = memory[4] * CELL_8_KM, memory[5] * CELL_8_KM
        absent = _ABSENT_FOOD[_survey_index(x, y)]
        # Keep earlier observations.
        excluded = int.from_bytes(memory[_SEARCH_MASK], "little") | absent
        if excluded == _ALL_SURVEY_CELLS:
            # Every candidate was ruled out. Restart the survey with today's observation.
            excluded = absent
        memory[_SEARCH_MASK] = excluded.to_bytes(5, "little")

        currents = _learned_currents(memory)
        if currents is None:
            return action

        gains = []
        for vx, vy in currents:
            sweep = 0
            for days in (3, 6, 9, 12):
                # Union the four projected neighborhoods so each center counts once per depth.
                sweep |= _REACHABLE_FOOD[_survey_index(x + days * vx, y + days * vy)]
            gains.append((sweep & ~excluded).bit_count())
        best_depth = max(range(len(gains)), key=gains.__getitem__)
        # A one-center gain keeps the base action.
        if gains[best_depth] >= gains[action.depth] + 2:
            return ACTIONS[best_depth]
        return action

    def _update_pose(self, snapshot: JellyfishSnapshot, had_food: bool) -> None:
        """Track drift at 16-bit precision on each axis, skipping the newborn's first turn.

        On first food contact, seed the position from the coarse tracker and aim
        the feeding waypoint 30 km beyond the contact point along the incoming current.
        """
        memory = snapshot.memory
        if not had_food:
            # Each coarse cell spans 256 precise ticks. Reuse the survey bytes for x and y.
            _POSE.pack_into(memory, 8, memory[4] << 8, memory[5] << 8)
        position_x, position_y = _POSE.unpack_from(memory, 8)
        vx, vy = snapshot.velocity
        age = snapshot.age_days
        if age > 1 or (age == 1 and snapshot.birth_day_of_year == 1):
            # Convert drift from km to ticks, then wrap each coordinate at the ocean seam.
            position_x = (position_x + round(vx * _POSE_SCALE)) & _POSITION_MASK
            position_y = (position_y + round(vy * _POSE_SCALE)) & _POSITION_MASK
            _POSE.pack_into(memory, 8, position_x, position_y)
        if not had_food:
            x, y = position_x / _POSE_SCALE, position_y / _POSE_SCALE
            # Dividing velocity by speed gives the entry direction for the 30 km offset.
            memory[12] = round((x + vx * 30 / snapshot.speed) / CELL_8_KM) & 255
            memory[13] = round((y + vy * 30 / snapshot.speed) / CELL_8_KM) & 255

    def _waypoint_action(
        self,
        snapshot: JellyfishSnapshot,
        vectors: tuple[tuple[float, float], ...],
        breeding: bool,
    ) -> Action:
        """Route from the precise position to the saved feeding waypoint or breeding origin."""
        memory = snapshot.memory
        if not memory[1] & _FLAG:
            # The search mask still occupies the precise position bytes.
            return super()._waypoint_action(snapshot, vectors, breeding)
        position_x, position_y = _POSE.unpack_from(memory, 8)
        x, y = position_x / _POSE_SCALE, position_y / _POSE_SCALE
        target_x, target_y = (
            (0, 0) if breeding else (memory[12] * CELL_8_KM, memory[13] * CELL_8_KM)
        )
        inside = snapshot.in_breeding_zone if breeding else snapshot.in_feeding_zone
        return ACTIONS[
            route_lp(
                vectors, _wrap_delta(target_x - x), _wrap_delta(target_y - y), inside
            )
        ]
