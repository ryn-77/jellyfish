from math import ceil, cos, floor, hypot, sin, sqrt, tau

from core.action import Action
from core.constants import OCEAN_SIZE, ZONE_RADIUS
from core.depth import Depth
from core.player import Player
from core.seasons import Season
from core.snapshot import JellyfishSnapshot
from players.group4.high_memory import (
    _DEPTHS,
    _first_turn,
)
from players.group4.high_memory import choose_action as _high_memory_act
from players.group4.one_byte import choose_depth as _one_byte_depth

_CELL = OCEAN_SIZE / 256
_RADIUS = ZONE_RADIUS / _CELL

_FOOD = 2
_BREEDING = 4
_PREDATOR = 6

_SEARCH_DEPTHS = (
    Depth.SURFACE,
    Depth.SHALLOW,
    Depth.MEDIUM,
)

_SECTORS = 15

# The route stores the destination bit, two depths, and the days left on each leg.
_ROUTE = 8
_STALLED = 11
_CLOSEST = 12
_HEADING_START = 13
_HEADING_END = 17
_ENTRY_RADIUS = 0.4 * _RADIUS


def _wrap(x):
    return (x + 128) % 256 - 128


def _distance_sq(a, b):
    return _wrap(a[0] - b[0]) ** 2 + _wrap(a[1] - b[1]) ** 2


def _read_site(memory, offset):
    x, y = memory[offset], memory[offset + 1]

    if x == 0 and y == 0:
        return None

    return x - 128, y - 128


def _write_site(memory, offset, point):
    x = (128 + round(point[0])) % 256
    y = (128 + round(point[1])) % 256

    # Reserve two zero bytes for an unknown location.
    if x == 0 and y == 0:
        x = 1

    memory[offset] = x
    memory[offset + 1] = y


def _forget_site(memory, offset):
    memory[offset] = 0
    memory[offset + 1] = 0


def _arrival_days(dx, dy, vx, vy):
    """Find the first whole day within the target radius on a straight leg."""
    speed_sq = vx * vx + vy * vy
    closest = (dx * vx + dy * vy) / speed_sq
    clearance = _ENTRY_RADIUS**2 - (dx * vy - dy * vx) ** 2 / speed_sq
    if clearance < 0:
        return None
    span = sqrt(clearance / speed_sq)
    first = max(1, ceil(closest - span))
    return first if first <= closest + span else None


class ReferencePlayer(Player):
    """Navigate with the zone locations that fit in memory."""

    # -----------------------------------------------------
    # Current estimation
    # -----------------------------------------------------

    def _observe_currents(self, s, heading_bytes):
        """Store each current heading using four bits."""

        stored_depths = _DEPTHS[: 2 * heading_bytes]
        if s.depth in stored_depths:
            sector = (round(s.heading * _SECTORS / 360) % _SECTORS) + 1
            slot, half = divmod(int(s.depth), 2)
            shift = half * 4
            s.memory[slot] = (s.memory[slot] & ~(15 << shift)) | (sector << shift)

        currents = {}

        for depth in stored_depths:
            slot, half = divmod(int(depth), 2)
            heading = (s.memory[slot] >> (4 * half)) & 15
            if heading == 0:
                continue

            angle = tau * (heading - 1) / _SECTORS
            speed = depth.speed / _CELL

            currents[depth] = (
                speed * sin(angle),
                -speed * cos(angle),
            )

        # Use the exact velocity of our current depth.
        currents[s.depth] = (
            s.velocity[0] / _CELL,
            s.velocity[1] / _CELL,
        )

        return currents

    # -----------------------------------------------------
    # Relative map and error correction
    # -----------------------------------------------------

    @staticmethod
    def _correct_site(point, inside, vx, vy):
        """Correct a location using observed zone membership."""

        x, y = point
        distance = hypot(x, y)

        if inside and distance > _RADIUS:
            # The estimated center must be closer.
            scale = (0.95 * _RADIUS) / distance
            return x * scale, y * scale

        if not inside and distance < _RADIUS:
            # The estimated center must be farther away.
            if distance < 1:
                # If we just exited, danger/food is probably
                # behind our direction of movement.
                x, y = -vx, -vy
                distance = hypot(x, y)

                if distance == 0:
                    x, y, distance = 1, 0, 1

            scale = (1.05 * _RADIUS) / distance
            return x * scale, y * scale

        return point

    def _map_step(self, s, vx, vy):
        # Use unbiased stochastic rounding for displacement in whole cells.
        return floor(vx + self.rng.random()), floor(vy + self.rng.random())

    def _update_map(self, s, target, food_offset):
        """Keep all zone locations relative to our position."""

        # Offspring inherit their parent's memory at the
        # spawn location, before the parent's next drift.
        vx, vy = (0.0, 0.0) if _first_turn(s) else s.velocity

        vx /= _CELL
        vy /= _CELL

        step_x, step_y = self._map_step(s, vx, vy)

        for site, inside in (
            (_FOOD, s.in_feeding_zone),
            (_BREEDING, s.in_breeding_zone),
            (_PREDATOR, s.in_predator_zone),
        ):
            offset = food_offset + site - _FOOD
            if offset + 1 >= len(s.memory):
                break

            old = _read_site(s.memory, offset)

            if old is None:
                if inside:
                    speed = hypot(vx, vy)

                    # Initially estimate the center as being
                    # slightly ahead of the entry location.
                    inset = (0.4 if site == _PREDATOR else 0.25) * _RADIUS

                    if speed > 0:
                        point = (
                            vx * inset / speed,
                            vy * inset / speed,
                        )
                    else:
                        point = (0, 0)

                    _write_site(s.memory, offset, point)

                continue

            # Update the zone's position relative to us.
            x = _wrap(old[0] - step_x)
            y = _wrap(old[1] - step_y)

            distance = hypot(x, y)

            # Arrived at a remembered destination, but it
            # is not actually here. Rediscover it.
            if not inside and site == target and distance < 0.08 * _RADIUS:
                _forget_site(s.memory, offset)
                continue

            # If we have found a safe part of a useful zone,
            # prefer that location over a questionable center.
            if (
                inside
                and site != _PREDATOR
                and not s.in_predator_zone
                and distance > 0.8 * _RADIUS
            ):
                x *= 0.25
                y *= 0.25

            point = self._correct_site((x, y), inside, vx, vy)

            _write_site(s.memory, offset, point)

    def _coarse_site(self, s, food, site):
        """Store the offset from food to another zone in two four-bit coordinates."""
        if food is None:
            s.memory[-1] = 0
            return None

        packed = s.memory[-1]
        point = None
        if packed:
            point = (
                _wrap(food[0] + (packed >> 4) * 16),
                _wrap(food[1] + (packed & 15) * 16),
            )

        if site == _BREEDING:
            # Remember a safe spawning point when we visit one.
            if not s.in_breeding_zone or s.in_predator_zone:
                return point
            if point is not None and hypot(*point) < 0.8 * _RADIUS:
                return point
            point = (0, 0)
        else:
            vx, vy = (v / _CELL for v in s.velocity)
            if point is not None:
                corrected = self._correct_site(point, s.in_predator_zone, vx, vy)
                if corrected == point:
                    return point
                point = corrected
            elif s.in_predator_zone:
                speed = hypot(vx, vy)
                inset = 0.4 * _RADIUS / speed if speed else 0
                point = vx * inset, vy * inset
            else:
                return None

        x = round((point[0] - food[0]) / 16) % 16
        y = round((point[1] - food[1]) / 16) % 16
        s.memory[-1] = (x << 4 | y) or 1
        return point

    # -----------------------------------------------------
    # Predator avoidance
    # -----------------------------------------------------

    @staticmethod
    def _risk(danger, point):
        """Soft penalty for proximity to estimated danger."""

        if danger is None:
            return 0.0

        distance = _distance_sq(danger, point)

        return 4 * max(
            0,
            (1.05 * _RADIUS) ** 2 - distance,
        )

    def _safe_goal(self, goal, danger):
        """Shift the destination away from overlapping danger."""

        if danger is None:
            return goal

        dx = _wrap(goal[0] - danger[0])
        dy = _wrap(goal[1] - danger[1])

        separation = hypot(dx, dy)

        if separation >= 1.5 * _RADIUS:
            return goal

        if separation == 0:
            dx, dy = -danger[0], -danger[1]
            separation = hypot(dx, dy)

            if separation == 0:
                dx, dy, separation = 1, 0, 1

        shift = min(
            0.65 * _RADIUS,
            1.5 * _RADIUS - separation,
        )

        return (
            _wrap(goal[0] + shift * dx / separation),
            _wrap(goal[1] + shift * dy / separation),
        )

    @staticmethod
    def _detour(goal, danger):
        """Choose a waypoint if the direct route crosses danger."""

        if danger is None:
            return goal

        gx, gy = goal
        length_sq = gx * gx + gy * gy

        if length_sq == 0:
            return goal

        # Select the predator zone's torus image nearest
        # the midpoint of our planned displacement.
        px = gx / 2 + _wrap(danger[0] - gx / 2)
        py = gy / 2 + _wrap(danger[1] - gy / 2)

        projection = (px * gx + py * gy) / length_sq

        if not 0 < projection < 1:
            return goal

        perpendicular_distance = hypot(
            px - projection * gx,
            py - projection * gy,
        )

        if perpendicular_distance > 1.15 * _RADIUS:
            return goal

        # Generate two possible waypoints around danger.
        length = hypot(gx, gy)
        nx, ny = -gy / length, gx / length

        offset = 1.4 * _RADIUS

        candidates = [
            (
                _wrap(px + offset * nx),
                _wrap(py + offset * ny),
            ),
            (
                _wrap(px - offset * nx),
                _wrap(py - offset * ny),
            ),
        ]

        # Choose the shorter estimated total detour.
        return min(
            candidates,
            key=lambda p: (
                hypot(*p)
                + hypot(
                    _wrap(gx - p[0]),
                    _wrap(gy - p[1]),
                )
            ),
        )

    def _escape(self, currents, danger):
        """Escape using direction rather than speed alone."""

        if danger is None or not currents:
            return Depth.SURFACE

        return max(
            currents,
            key=lambda depth: (
                _distance_sq(
                    danger,
                    (
                        3 * currents[depth][0],
                        3 * currents[depth][1],
                    ),
                )
                + _distance_sq(danger, currents[depth])
            ),
        )

    # -----------------------------------------------------
    # Navigation
    # -----------------------------------------------------

    def _travel(self, goal, danger, currents):
        """Evaluate short routes involving up to two currents."""

        initial_distance = _distance_sq(goal, (0, 0))

        if initial_distance < (0.5 * _RADIUS) ** 2:
            horizons = (2, 8, 24)
        else:
            horizons = (8, 24)

        for days in horizons:
            best_depth = None
            best_score = initial_distance

            for first, (vx, vy) in currents.items():
                # First leg.
                mid = (
                    _wrap(days * vx),
                    _wrap(days * vy),
                )

                first_risk = (
                    self._risk(danger, (vx, vy))
                    + self._risk(
                        danger,
                        (days * vx / 2, days * vy / 2),
                    )
                    + self._risk(danger, mid)
                )

                first_distance = _distance_sq(goal, mid)

                # A single-current route is also valid.
                best_endpoint = first_distance + self._risk(danger, mid)

                for wx, wy in currents.values():
                    # Optional second leg at another depth.
                    end = (
                        _wrap(mid[0] + days * wx),
                        _wrap(mid[1] + days * wy),
                    )

                    second_mid = (
                        _wrap(mid[0] + days * wx / 2),
                        _wrap(mid[1] + days * wy / 2),
                    )

                    score = (
                        _distance_sq(goal, end)
                        + self._risk(danger, second_mid)
                        + self._risk(danger, end)
                    )

                    best_endpoint = min(best_endpoint, score)

                # Reward routes that improve both immediate
                # and longer-term positioning.
                score = 0.8 * best_endpoint + 0.2 * first_distance + first_risk

                if score < best_score:
                    best_score = score
                    best_depth = first

            if best_depth is not None:
                return best_depth

        # No promising route found.
        return None

    def _travel_to_zone(self, s, target, goal, waypoint, danger, currents):
        return self._travel(waypoint, danger, currents)

    def _hold(self, goal, danger, currents):
        """Stay in a useful zone while avoiding predator drift."""

        if not currents:
            return Depth.DEEP

        return min(
            currents,
            key=lambda depth: (
                _distance_sq(goal, currents[depth])
                + self._risk(danger, currents[depth])
                + 0.05 * hypot(*currents[depth]) ** 2
            ),
        )

    def _hold_zone(self, s, target, goal, danger, currents):
        return self._hold(self._safe_goal(goal, danger), danger, currents)

    # -----------------------------------------------------
    # Exploration
    # -----------------------------------------------------

    def _search_candidates(self, s, currents, danger):
        return [
            depth
            for depth in _SEARCH_DEPTHS
            if (depth not in currents or self._risk(danger, currents[depth]) == 0)
        ]

    def _explore(self, s, currents, danger):
        """Ride currents for sustained periods with randomness."""

        candidates = self._search_candidates(s, currents, danger)
        if not candidates:
            # All faster currents appear dangerous.
            if currents:
                return min(
                    currents,
                    key=lambda d: self._risk(danger, currents[d]),
                )

            return Depth.SURFACE

        if s.depth not in candidates or self.rng.randrange(12) == 0:
            return self.rng.choice(candidates)

        return s.depth

    # -----------------------------------------------------
    # Small-memory fallback
    # -----------------------------------------------------

    def _simple(self, s, inside):
        if s.in_predator_zone:
            return Depth.SURFACE

        if inside:
            return Depth.DEEP

        if s.depth == Depth.DEEP or self.rng.randrange(12) == 0:
            return self.rng.choice(_SEARCH_DEPTHS)

        return s.depth

    def _drift_toward(self, s, goal, inside, currents):
        if goal is None:
            return self._simple(s, inside)
        # Compare several days of drift. A fast current can reach food
        # across the ocean boundary even when it initially moves away.
        if inside and hypot(*goal) < 0.7 * _RADIUS:
            return Depth.DEEP
        horizons = (1, 4) if inside else (4, 12, 24, 40)
        best = None
        best_score = hypot(*goal)
        for depth, (vx, vy) in currents.items():
            for days in horizons:
                distance = _distance_sq(goal, (days * vx, days * vy)) ** 0.5
                score = distance + days * 0.5
                if score < best_score:
                    best_score = score
                    best = depth
        if best is not None:
            return best
        return self.rng.choice(_DEPTHS)

    # -----------------------------------------------------
    # Main policy
    # -----------------------------------------------------

    def act(self, s: JellyfishSnapshot) -> Action:
        # Only seek breeding when reproduction is useful.
        breeding = (
            s.season in (Season.FALL, Season.WINTER) and s.reproduction_capacity > 0
        )

        target = _BREEDING if breeding else _FOOD

        inside = s.in_breeding_zone if breeding else s.in_feeding_zone

        eat = s.season == Season.SUMMER and s.in_feeding_zone

        reproduce = (
            s.season == Season.WINTER
            and s.in_breeding_zone
            and s.reproduction_capacity > 0
        )

        def action(depth):
            return Action(
                depth=depth,
                eat=eat,
                reproduce=reproduce,
            )

        size = len(s.memory)
        if size == 1:
            return action(_one_byte_depth(s, self.rng))

        # Store up to two heading bytes before the two food coordinates.
        food_offset = min(2, size - 2)
        currents = self._observe_currents(s, food_offset)
        self._update_map(s, target, food_offset)
        food = _read_site(s.memory, food_offset)

        danger = _read_site(s.memory, _PREDATOR) if size >= 8 else None
        if size == 7:
            danger = self._coarse_site(s, food, _PREDATOR)
        goal = food
        if size == 5:
            breeding_site = self._coarse_site(s, food, _BREEDING)
        else:
            breeding_site = _read_site(s.memory, _BREEDING) if size >= 6 else None
        if breeding:
            goal = breeding_site

        # Predator escape takes priority over navigation.
        if s.in_predator_zone:
            if size == 7:
                # The coarse map can put the predator on the wrong side of us.
                return action(Depth.SURFACE)
            return action(self._escape(currents, danger))

        if inside and goal is None:
            return action(Depth.DEEP)

        if size <= 3:
            return action(self._drift_toward(s, goal, inside, currents))

        for depth in _DEPTHS:
            if depth not in currents:
                return action(depth)

        # No known destination: explore.
        if goal is None:
            return action(self._explore(s, currents, danger))

        # Already inside the desired zone.
        if inside:
            return action(self._hold_zone(s, target, goal, danger, currents))

        safe_goal = self._safe_goal(goal, danger)
        # Avoid getting stuck at an inaccurate safe waypoint.
        if hypot(*safe_goal) < 0.08 * _RADIUS:
            safe_goal = goal

        # A coarse danger estimate affects route cost. Use a detour only
        # when the map stores the full predator coordinates.
        waypoint = safe_goal if size == 7 else self._detour(safe_goal, danger)

        depth = self._travel_to_zone(s, target, goal, waypoint, danger, currents)

        if size == 7 and danger is not None and depth is None:
            depth = self._drift_toward(s, goal, False, currents)

        if depth is None:
            depth = self._explore(s, currents, danger)

        return action(depth)


class Player4(ReferencePlayer):
    """Tiered policy: 1-31B legacy strategies, 32-1024B high-memory engine."""

    _route_min_memory = _HEADING_END
    _high_memory_min = 32

    def act(self, s: JellyfishSnapshot) -> Action:
        if type(self) is Player4 and len(s.memory) >= self._high_memory_min:
            return _high_memory_act(s, self.lifetime_days, self.rng)
        return super().act(s)

    def _observe_currents(self, s, heading_bytes):
        if len(s.memory) >= _HEADING_END:
            s.memory[_HEADING_START + s.depth] = round(s.heading * 256 / 360) % 256
        return super()._observe_currents(s, heading_bytes)

    def _update_map(self, s, target, food_offset):
        super()._update_map(s, target, food_offset)
        if len(s.memory) < self._route_min_memory:
            return
        memory = s.memory
        goal = _read_site(memory, target)
        inside = s.in_breeding_zone if target == _BREEDING else s.in_feeding_zone
        if (
            goal is None
            or inside
            or s.in_predator_zone
            or _first_turn(s)
            or (memory[_ROUTE] & 1) != int(target == _BREEDING)
        ):
            memory[_ROUTE:_HEADING_START] = bytes(
                (int(target == _BREEDING), 0, 0, 0, 255)
            )

    def _safe_leg(self, danger, x, y, vx, vy, days):
        return danger is None or all(
            self._risk(danger, (x + step * vx, y + step * vy)) == 0
            for step in range(1, days + 1)
        )

    def _route(self, goal, danger, currents):
        best_days = 55
        best_route = None
        for first, (vx, vy) in currents.items():
            for first_days in (0, 4, 8, 16, 24, 32):
                if first_days >= best_days:
                    break
                x, y = vx * first_days, vy * first_days
                dx, dy = _wrap(goal[0] - x), _wrap(goal[1] - y)
                if (
                    first_days
                    and hypot(dx, dy) <= _ENTRY_RADIUS
                    and self._safe_leg(danger, 0, 0, vx, vy, first_days)
                ):
                    best_days = first_days
                    best_route = first, first_days, first, 0
                for second, (wx, wy) in currents.items():
                    second_days = _arrival_days(dx, dy, wx, wy)
                    if second_days is None or first_days + second_days >= best_days:
                        continue
                    if self._safe_leg(
                        danger, 0, 0, vx, vy, first_days
                    ) and self._safe_leg(danger, x, y, wx, wy, second_days):
                        best_days = first_days + second_days
                        best_route = first, first_days, second, second_days
        return best_route

    def _travel_to_zone(self, s, target, goal, waypoint, danger, currents):
        memory = s.memory
        if len(memory) >= self._route_min_memory:
            distance = round(hypot(*goal))
            if distance + 6 < memory[_CLOSEST]:
                memory[_CLOSEST] = distance
                memory[_STALLED] = 0
            elif not (memory[_ROUTE + 1] or memory[_ROUTE + 2]):
                memory[_STALLED] += 1
                if memory[_STALLED] >= 16:
                    memory[_STALLED] = 0
                    planned_currents = currents
                    if len(memory) >= _HEADING_END:
                        planned_currents = {}
                        for depth in currents:
                            angle = memory[_HEADING_START + depth] * tau / 256
                            speed = depth.speed / _CELL
                            planned_currents[depth] = (
                                speed * sin(angle),
                                -speed * cos(angle),
                            )
                        planned_currents[s.depth] = currents[s.depth]
                    route = self._route(goal, danger, planned_currents)
                    if route is not None:
                        first, first_days, second, second_days = route
                        memory[_ROUTE] = (
                            (memory[_ROUTE] & 1) | (first << 1) | (second << 3)
                        )
                        memory[_ROUTE + 1] = first_days
                        memory[_ROUTE + 2] = second_days
            for slot, shift in ((1, 1), (2, 3)):
                if memory[_ROUTE + slot]:
                    depth = Depth((memory[_ROUTE] >> shift) & 3)
                    if self._risk(danger, currents[depth]) == 0:
                        memory[_ROUTE + slot] -= 1
                        return depth
                    memory[_ROUTE + 1] = memory[_ROUTE + 2] = 0
                    break
        return super()._travel_to_zone(s, target, goal, waypoint, danger, currents)
