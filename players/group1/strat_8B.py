"""8-byte strategy: Existing Group 1 Waypoint Navigator (preserved intact).

8-byte (64-bit) memory layout (inherited by all offspring):
    memory[0] bit  7    (1b): was_in_predator flag (1 if inside predator zone yesterday)
    memory[0] bits 6..0 (7b): SURFACE heading bin  (0=unknown, 1..127 ≈ 2.8 deg/bin)
    memory[1] bit  7    (1b): has_food flag        (1 once feeding zone (fx, fy) is saved)
    memory[1] bits 6..0 (7b): SHALLOW heading bin  (0=unknown, 1..127 ≈ 2.8 deg/bin)
    memory[2] bit  7    (1b): unused               (always 0)
    memory[2] bits 6..0 (7b): MEDIUM heading bin   (0=unknown, 1..127 ≈ 2.8 deg/bin)
    memory[3] bit  7    (1b): unused               (always 0)
    memory[3] bits 6..0 (7b): DEEP heading bin     (0=unknown, 1..127 ≈ 2.8 deg/bin)
    memory[4] bits 7..0 (8b): dead-reckoned current x on 256-cell torus (origin 0 = breeding spawn)
    memory[5] bits 7..0 (8b): dead-reckoned current y on 256-cell torus (origin 0 = breeding spawn)
    memory[6] bits 7..0 (8b): memorized feeding zone fx on 256-cell torus
    memory[7] bits 7..0 (8b): memorized feeding zone fy on 256-cell torus
"""

from __future__ import annotations

from core.action import Action
from core.player import Player
from core.snapshot import JellyfishSnapshot
from players.group1.common import (
    ACTIONS,
    DEEP_SPEED,
    VELOCITIES_127,
    advance_8,
    best_cross_depth,
    displacement_8,
    route_lp,
    seasonal_fallback,
)

_FLAG = 128
_HEADING_MASK = _FLAG - 1  # 127 heading bins
_ONE_WAY_GAP = 118  # ~335 deg empty arc => all 4 currents within ~25 deg cone
_VEL0, _VEL1, _VEL2, _VEL3 = VELOCITIES_127


def _is_one_way(h0: int, h1: int, h2: int, h3: int) -> bool:
    o0, o1, o2, o3 = sorted((h0, h1, h2, h3))
    max_gap = max(o1 - o0, o2 - o1, o3 - o2, _HEADING_MASK - (o3 - o0))
    return max_gap >= _ONE_WAY_GAP


class Strat8B(Player):
    """Existing Group 1 8-byte waypoint-navigating policy."""

    def act(self, snapshot: JellyfishSnapshot) -> Action:
        """Update jellyfish memory in place and choose today's depth action."""
        memory = snapshot.memory
        m0 = memory[0]
        m1 = memory[1]
        was_in_predator = bool(m0 & _FLAG)
        has_food = bool(m1 & _FLAG)
        h0 = m0 & _HEADING_MASK
        h1 = m1 & _HEADING_MASK
        h2 = memory[2] & _HEADING_MASK
        h3 = memory[3] & _HEADING_MASK

        # Record the current depth's heading bin if we haven't learned it yet.
        depth = int(snapshot.depth)
        if depth == 0 and not h0:
            h0 = round(snapshot.heading * _HEADING_MASK / 360) % _HEADING_MASK + 1
            memory[0] = (m0 & _FLAG) | h0
        elif depth == 1 and not h1:
            h1 = round(snapshot.heading * _HEADING_MASK / 360) % _HEADING_MASK + 1
            memory[1] = (m1 & _FLAG) | h1
        elif depth == 2 and not h2:
            h2 = round(snapshot.heading * _HEADING_MASK / 360) % _HEADING_MASK + 1
            memory[2] = (memory[2] & _FLAG) | h2
        elif depth == 3 and not h3:
            h3 = round(snapshot.heading * _HEADING_MASK / 360) % _HEADING_MASK + 1
            memory[3] = (memory[3] & _FLAG) | h3

        vectors = (_VEL0[h0], _VEL1[h1], _VEL2[h2], _VEL3[h3])

        # Dead-reckon yesterday's drift (skip newborns' first turn).
        x = memory[4]
        y = memory[5]
        vx, vy = snapshot.velocity
        age = snapshot.age_days
        if age > 1 or (age == 1 and snapshot.birth_day_of_year == 1):
            x = advance_8(self.rng, x, vx)
            y = advance_8(self.rng, y, vy)
            memory[4] = x
            memory[5] = y

        # Predator escape: on entry pick fastest opposing current (else SURFACE) and hold until out.
        in_pred = snapshot.in_predator_zone
        memory[0] = h0 | (_FLAG if in_pred else 0)
        if in_pred:
            if was_in_predator:
                return ACTIONS[depth]

            escape = 0
            best_proj = float("inf")
            for layer in (0, 1, 2, 3):
                cx, cy = vectors[layer]
                proj = cx * vx + cy * vy
                if proj < best_proj:
                    best_proj = proj
                    escape = layer
            if best_proj < -DEEP_SPEED * snapshot.speed:
                return ACTIONS[escape]
            return ACTIONS[0]

        # Save feeding coordinates on first entry (inherited by offspring).
        if snapshot.in_feeding_zone and not has_food:
            memory[6] = x
            memory[7] = y
            memory[1] = h1 | _FLAG
            has_food = True

        # Take 1 extra buffer step away from the predator boundary on exit.
        if was_in_predator:
            return ACTIONS[depth]

        # Visit any unlearned depth first (takes 3 days once per lineage).
        if not h0:
            return ACTIONS[0]
        if not h1:
            return ACTIONS[1]
        if not h2:
            return ACTIONS[2]
        if not h3:
            return ACTIONS[3]

        # Narrow-cone / collinear oceans: fall back to seasonal speed pacing.
        if _is_one_way(h0, h1, h2, h3):
            return seasonal_fallback(snapshot)

        # Head back to breeding in late Fall/Winter if carrying capacity; else target feeding.
        breeding = snapshot.reproduction_capacity > 0 and snapshot.day_of_year >= 215
        if not breeding and not has_food:
            cross = best_cross_depth(vectors)
            return ACTIONS[cross if self.rng.random() < 0.65 else 0]

        return self._waypoint_action(snapshot, vectors, breeding)

    def _waypoint_action(
        self,
        snapshot: JellyfishSnapshot,
        vectors: tuple[tuple[float, float], ...],
        breeding: bool,
    ) -> Action:
        memory = snapshot.memory
        x, y = memory[4], memory[5]
        target_x, target_y = (0, 0) if breeding else (memory[6], memory[7])
        inside = snapshot.in_breeding_zone if breeding else snapshot.in_feeding_zone
        choice = route_lp(
            vectors, displacement_8(target_x, x), displacement_8(target_y, y), inside
        )
        return ACTIONS[choice]
