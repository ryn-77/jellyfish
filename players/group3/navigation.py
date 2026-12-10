"""Pure navigation math for group 3's jellyfish (no memory, no simulator state).

Conventions:
- A *point* / *velocity* is an (x, y) tuple in km (x east, y south).
- Positions live on a 1000 km torus and are kept wrapped onto [-500, 500).
- A *movement plan* is a list with the number of days to ride each depth,
  executed in depth order (surface first).
"""

from __future__ import annotations

from functools import lru_cache
from itertools import product
from math import atan2, ceil, cos, hypot, inf, pi, sin, sqrt

from core import constants

Point = tuple[float, float]
MovementPlan = list[int]

OCEAN_SIZE = constants.OCEAN_SIZE
HALF_OCEAN_SIZE = OCEAN_SIZE / 2
ZONE_RADIUS = constants.ZONE_RADIUS
CURRENT_SPEEDS = constants.CURRENT_SPEEDS
NUMBER_OF_DEPTHS = len(CURRENT_SPEEDS)
HEADING_STEPS_PER_CIRCLE = 1 << 16

# Zone center estimation.
MINIMUM_USABLE_CHORD_KM = 60.0  # shorter chords are too sensitive to error
# Mirror candidates this close to the chord midpoint are treated as one point.
NEGLIGIBLE_MIRROR_OFFSET_KM = 20.0

# Travel planning.
TORUS_IMAGE_RANGE = 1  # 3x3 copies of the destination
FALLBACK_TORUS_IMAGE_RANGE = 3  # wider search when currents are near-degenerate
MAXIMUM_ROUNDING_FIX_STEPS = 4
NEGATIVE_DAYS_TOLERANCE = 1e-9

# Loiter planning.
MAXIMUM_LOITER_CYCLE_DAYS = 20
MAXIMUM_LOITER_EXCURSION_KM = 50.0

# Comb (grid search) planning.
COMB_MAIN_LEG_DAYS = 25  # 25 days at the surface = one 1000 km sweep
COMB_LANE_SPACING_KM = 333.0
MAXIMUM_COMB_SECONDARY_DAYS = 60
# How far outside the predator a one-way route should pass.
GRAZE_MARGIN_KM = 20.0
# A sideways current slower than this is not worth a jog.
MINIMUM_JOG_SPEED_KM_PER_DAY = 1.0


# ------------------------------------------------------------ torus geometry
def wrap_centered(coordinate: float) -> float:
    """Wrap one coordinate onto [-500, 500)."""
    return (coordinate + HALF_OCEAN_SIZE) % OCEAN_SIZE - HALF_OCEAN_SIZE


def wrap_point(point: Point) -> Point:
    return (wrap_centered(point[0]), wrap_centered(point[1]))


def add_vectors(first: Point, second: Point) -> Point:
    return (first[0] + second[0], first[1] + second[1])


def torus_displacement(origin: Point, destination: Point) -> Point:
    """Shortest vector from origin to destination on the torus."""
    return (
        wrap_centered(destination[0] - origin[0]),
        wrap_centered(destination[1] - origin[1]),
    )


def torus_distance(first: Point, second: Point) -> float:
    return hypot(*torus_displacement(first, second))


def dot(first: Point, second: Point) -> float:
    return first[0] * second[0] + first[1] * second[1]


def scale_vector(point: Point, factor: float) -> Point:
    return (point[0] * factor, point[1] * factor)


# ---------------------------------------------------------- current headings
def heading_degrees_to_steps(heading_degrees: float) -> int:
    """Quantize a compass heading to uint16 steps of a full circle."""
    steps = round(heading_degrees / 360.0 * HEADING_STEPS_PER_CIRCLE)
    return steps % HEADING_STEPS_PER_CIRCLE


def velocity_from_heading_steps(heading_steps: int, speed: float) -> Point:
    """Velocity of a current (compass heading: 0 = north = -y, 90 = east = +x)."""
    heading_radians = heading_steps / HEADING_STEPS_PER_CIRCLE * 2 * pi
    return (speed * sin(heading_radians), -speed * cos(heading_radians))


def velocities_from_heading_steps(heading_steps_per_depth: list[int]) -> list[Point]:
    """Velocity of the current at every depth (speeds are fixed by the rules)."""
    return [
        velocity_from_heading_steps(heading_steps, speed)
        for heading_steps, speed in zip(heading_steps_per_depth, CURRENT_SPEEDS)
    ]


def classify_currents(heading_steps: list[int], known: list[bool]) -> str:
    """``one``, ``opposite``, ``general``, or ``unknown``.

    Bins are 24 degrees. One bin is a shared heading. Exactly two bins at
    least six bins apart are a pair of opposite lanes. Anything else can steer.
    """
    if len(known) < NUMBER_OF_DEPTHS or not all(known[:NUMBER_OF_DEPTHS]):
        return "unknown"
    sector_count = 15
    codes = []
    for steps in heading_steps[:NUMBER_OF_DEPTHS]:
        degrees = (steps % HEADING_STEPS_PER_CIRCLE) * 360.0 / HEADING_STEPS_PER_CIRCLE
        codes.append(int(degrees // (360.0 / sector_count)) % sector_count)
    lanes = sorted(set(codes))
    if len(lanes) == 1:
        return "one"
    if len(lanes) == 2:
        span = min(
            (lanes[1] - lanes[0]) % sector_count,
            (lanes[0] - lanes[1]) % sector_count,
        )
        if span >= 6:
            return "opposite"
    return "general"


# ------------------------------------------------------- zone center estimate
def approximate_border_point(position_after_crossing: Point, velocity: Point) -> Point:
    """Border point of a crossing detected today: halfway along yesterday's drift."""
    return wrap_point(
        (
            position_after_crossing[0] - velocity[0] / 2,
            position_after_crossing[1] - velocity[1] / 2,
        )
    )


def inward_direction(velocity: Point, is_entry: bool) -> Point:
    """Direction pointing into the zone at a crossing (reverse it for exits)."""
    return velocity if is_entry else (-velocity[0], -velocity[1])


def estimate_zone_center(
    first_border_point: Point,
    first_inward_direction: Point,
    second_border_point: Point,
    second_inward_direction: Point,
    known_interior_points: tuple[Point, ...] = (),
    radius: float = ZONE_RADIUS,
) -> Point | None:
    """Center of the circle through two border points, or None if unusable.

    The two points form a chord; the center lies on its perpendicular bisector
    at distance sqrt(r^2 - half_chord^2) from the midpoint, on either side.
    The true center must lie on the inward side of both crossings and within
    one radius of every known interior point. The estimate is only returned
    when exactly one of the two mirror candidates passes (a straight pass
    through the zone cannot tell them apart).
    """
    # Unwrap the second point next to the first so the chord is a plain vector.
    chord = torus_displacement(first_border_point, second_border_point)
    chord_length = hypot(*chord)
    if chord_length < MINIMUM_USABLE_CHORD_KM:
        return None

    half_chord = min(chord_length / 2, radius)  # clamp approximation overshoot
    midpoint_to_center = sqrt(radius * radius - half_chord * half_chord)
    midpoint = (
        first_border_point[0] + chord[0] / 2,
        first_border_point[1] + chord[1] / 2,
    )
    if midpoint_to_center <= NEGLIGIBLE_MIRROR_OFFSET_KM:
        return wrap_point(midpoint)  # near-diameter chord: candidates coincide

    chord_normal = (-chord[1] / chord_length, chord[0] / chord_length)
    crossings = (
        (first_border_point, first_inward_direction),
        (second_border_point, second_inward_direction),
    )

    def is_consistent(candidate_center: Point) -> bool:
        for border_point, inward in crossings:
            to_center = torus_displacement(border_point, candidate_center)
            if to_center[0] * inward[0] + to_center[1] * inward[1] <= 0:
                return False
        return all(
            torus_distance(interior_point, candidate_center) <= radius
            for interior_point in known_interior_points
        )

    consistent_centers = [
        candidate_center
        for candidate_center in (
            wrap_point(
                (
                    midpoint[0] + side * midpoint_to_center * chord_normal[0],
                    midpoint[1] + side * midpoint_to_center * chord_normal[1],
                )
            )
            for side in (1.0, -1.0)
        )
        if is_consistent(candidate_center)
    ]
    return consistent_centers[0] if len(consistent_centers) == 1 else None


def _solve_linear_system(
    matrix: list[list[float]], rhs: list[float]
) -> list[float] | None:
    """Gaussian elimination. Returns None when the rows do not determine a solution."""
    size = len(rhs)
    augmented = [list(row) + [rhs[index]] for index, row in enumerate(matrix)]
    for column in range(size):
        pivot_row = max(
            range(column, size), key=lambda row: abs(augmented[row][column])
        )
        if abs(augmented[pivot_row][column]) < 1e-9:
            return None
        augmented[column], augmented[pivot_row] = (
            augmented[pivot_row],
            augmented[column],
        )
        scale = augmented[column][column]
        for entry in range(column, size + 1):
            augmented[column][entry] /= scale
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            for entry in range(column, size + 1):
                augmented[row][entry] -= factor * augmented[column][entry]
    return [augmented[row][size] for row in range(size)]


def _center_matches_samples(
    center: Point,
    samples: list[tuple[Point, Point]],
    radius: float,
    radius_tolerance: float = 25.0,
) -> bool:
    """True when the center is inward of every crossing and near the known radius."""
    for border_point, inward in samples:
        if dot(torus_displacement(border_point, center), inward) <= 0:
            return False
        if abs(torus_distance(border_point, center) - radius) > radius_tolerance:
            return False
    return True


def estimate_zone_center_from_samples(
    samples: list[tuple[Point, Point]],
    radius: float = ZONE_RADIUS,
) -> Point | None:
    """Center from every border crossing, not just the first pair.

    Each sample is a border point and a direction that points into the zone.
    Two samples use the chord solver. Three or more are rows of the linearized
    circle equations ``2 p · c + k = |p|²``; the candidate still has to sit on
    the inward side of every crossing. A set whose longest chord is under
    ``MINIMUM_USABLE_CHORD_KM`` is rejected.
    """
    if len(samples) < 2:
        return None
    origin = samples[0][0]
    local_points = [torus_displacement(origin, point) for point, _ in samples]
    longest_chord = max(
        hypot(
            local_points[i][0] - local_points[j][0],
            local_points[i][1] - local_points[j][1],
        )
        for i in range(len(local_points))
        for j in range(i + 1, len(local_points))
    )
    if longest_chord < MINIMUM_USABLE_CHORD_KM:
        return None
    if len(samples) == 2:
        return estimate_zone_center(
            samples[0][0], samples[0][1], samples[1][0], samples[1][1]
        )

    rows = [
        (2.0 * point[0], 2.0 * point[1], 1.0, point[0] * point[0] + point[1] * point[1])
        for point in local_points
    ]
    matrix = [[row[0], row[1], row[2]] for row in rows]
    rhs = [row[3] for row in rows]
    # Normal equations keep this a 3×3 even when there are many crossings.
    normal = [[0.0, 0.0, 0.0] for _ in range(3)]
    normal_rhs = [0.0, 0.0, 0.0]
    for row, target in zip(matrix, rhs):
        for i in range(3):
            normal_rhs[i] += row[i] * target
            for j in range(3):
                normal[i][j] += row[i] * row[j]
    solved = _solve_linear_system(normal, normal_rhs)
    if solved is not None:
        center = wrap_point((origin[0] + solved[0], origin[1] + solved[1]))
        if _center_matches_samples(center, samples, radius):
            return center

    # Fall back to the longest chord when the least-squares point is inconsistent.
    best_pair: tuple[int, int] | None = None
    best_length = -1.0
    for i in range(len(local_points)):
        for j in range(i + 1, len(local_points)):
            chord = hypot(
                local_points[i][0] - local_points[j][0],
                local_points[i][1] - local_points[j][1],
            )
            if chord > best_length:
                best_length, best_pair = chord, (i, j)
    if best_pair is None:
        return None
    first, second = best_pair
    return estimate_zone_center(
        samples[first][0],
        samples[first][1],
        samples[second][0],
        samples[second][1],
    )


# ------------------------------------------------------------ movement plans
def plan_total_days(plan: MovementPlan) -> int:
    return sum(plan)


def days_until_within(
    plan: MovementPlan,
    velocities: list[Point],
    displacement: Point,
    radius: float = ZONE_RADIUS,
) -> int:
    """Days of walking `plan` before we are within `radius` of the destination.

    `displacement` is the destination in the same unwrapped frame the plan was
    solved in. The full plan length is returned when the path never enters.
    """
    # The solver may walk to a torus image other than the shortest vector.
    net = plan_net_displacement(plan, velocities)
    target = displacement
    best_gap = float("inf")
    for horizontal in range(
        -FALLBACK_TORUS_IMAGE_RANGE, FALLBACK_TORUS_IMAGE_RANGE + 1
    ):
        for vertical in range(
            -FALLBACK_TORUS_IMAGE_RANGE, FALLBACK_TORUS_IMAGE_RANGE + 1
        ):
            image = (
                displacement[0] + horizontal * OCEAN_SIZE,
                displacement[1] + vertical * OCEAN_SIZE,
            )
            gap = hypot(image[0] - net[0], image[1] - net[1])
            if gap < best_gap:
                best_gap, target = gap, image
    position = (0.0, 0.0)
    total_days = plan_total_days(plan)
    for day in range(total_days):
        offset = (target[0] - position[0], target[1] - position[1])
        if hypot(*offset) <= radius:
            return day
        depth_index = depth_index_for_plan_day(plan, day)
        position = add_vectors(position, velocities[depth_index])
    return total_days


def depth_index_for_plan_day(plan: MovementPlan, day_in_plan: int) -> int:
    """Depth to ride on a given (0-based) day of a plan; legs run in depth order."""
    days_before_leg = 0
    for depth_index, leg_days in enumerate(plan):
        if day_in_plan < days_before_leg + leg_days:
            return depth_index
        days_before_leg += leg_days
    return NUMBER_OF_DEPTHS - 1  # past the end: default to the slowest current


def plan_net_displacement(plan: MovementPlan, velocities: list[Point]) -> Point:
    return (
        sum(days * velocity[0] for days, velocity in zip(plan, velocities)),
        sum(days * velocity[1] for days, velocity in zip(plan, velocities)),
    )


# ------------------------------------------------------------ travel planning
def _solve_two_current_days(
    first_velocity: Point, second_velocity: Point, displacement: Point
) -> tuple[float, float] | None:
    """Fractional days (a, b) with a*first + b*second = displacement, both >= 0."""
    determinant = (
        first_velocity[0] * second_velocity[1] - first_velocity[1] * second_velocity[0]
    )
    if abs(determinant) < 1e-9:
        return None  # parallel currents cannot span the plane
    first_days = (
        displacement[0] * second_velocity[1] - displacement[1] * second_velocity[0]
    ) / determinant
    second_days = (
        first_velocity[0] * displacement[1] - first_velocity[1] * displacement[0]
    ) / determinant
    if first_days < -NEGATIVE_DAYS_TOLERANCE or second_days < -NEGATIVE_DAYS_TOLERANCE:
        return None
    return (max(first_days, 0.0), max(second_days, 0.0))


def _fractional_plan_candidates(
    displacement: Point, velocities: list[Point], image_range: int
) -> list[tuple[list[float], Point]]:
    """Every two-current way to reach any torus image of the destination.

    For one image, the least-days linear program has an optimum using at most
    two currents, so pairs of currents are all that need enumerating. Each
    candidate is (fractional days per depth, unwrapped displacement), and the
    list is sorted from fewest to most total days.
    """
    candidates: list[tuple[list[float], Point]] = []
    image_offsets = range(-image_range, image_range + 1)
    for horizontal_wraps in image_offsets:
        for vertical_wraps in image_offsets:
            image_displacement = (
                displacement[0] + horizontal_wraps * OCEAN_SIZE,
                displacement[1] + vertical_wraps * OCEAN_SIZE,
            )
            for first_depth in range(NUMBER_OF_DEPTHS):
                for second_depth in range(first_depth + 1, NUMBER_OF_DEPTHS):
                    solution = _solve_two_current_days(
                        velocities[first_depth],
                        velocities[second_depth],
                        image_displacement,
                    )
                    if solution is None:
                        continue
                    fractional_days = [0.0] * NUMBER_OF_DEPTHS
                    fractional_days[first_depth] = solution[0]
                    fractional_days[second_depth] = solution[1]
                    candidates.append((fractional_days, image_displacement))
    candidates.sort(key=lambda candidate: sum(candidate[0]))
    return candidates


def count_days_in_zone(
    plan: MovementPlan,
    velocities: list[Point],
    zone_center_offset: Point,
    radius: float = ZONE_RADIUS,
) -> int:
    """Days of a plan that start inside a zone (the engine senses once a day).

    `zone_center_offset` is the zone center relative to where the plan starts.
    The starting day itself is not counted: no plan can change it.
    """
    days_in_zone = 0
    position = (0.0, 0.0)
    for leg_days, velocity in zip(plan, velocities):
        for _ in range(leg_days):
            position = add_vectors(position, velocity)
            if torus_distance(position, zone_center_offset) <= radius:
                days_in_zone += 1
    return days_in_zone


def _safest_then_fastest_candidate(
    candidates: list[tuple[list[float], Point]],
    velocities: list[Point],
    predator_center_offset: Point | None,
) -> tuple[list[float], Point]:
    """Candidate with the fewest predator-zone days; ties go to the fastest."""
    if predator_center_offset is None:
        return candidates[0]
    best_candidate = candidates[0]
    fewest_predator_days: int | None = None
    for candidate in candidates:  # already sorted fastest first
        rounded_plan = [round(days) for days in candidate[0]]
        predator_days = count_days_in_zone(
            rounded_plan, velocities, predator_center_offset
        )
        if fewest_predator_days is None or predator_days < fewest_predator_days:
            fewest_predator_days, best_candidate = predator_days, candidate
        if predator_days == 0:
            break  # fastest fully safe route: nothing later can beat it
    return best_candidate


def _reduce_rounding_error(
    plan: MovementPlan, velocities: list[Point], displacement: Point
) -> MovementPlan:
    """Nudge every leg by -1 / 0 / +1 day (jointly) while the plan gets closer."""
    plan = list(plan)
    achieved = plan_net_displacement(plan, velocities)
    residual = (displacement[0] - achieved[0], displacement[1] - achieved[1])
    for _ in range(MAXIMUM_ROUNDING_FIX_STEPS):
        best_error = hypot(*residual)
        best_changes: tuple[int, ...] | None = None
        for day_changes in product((-1, 0, 1), repeat=NUMBER_OF_DEPTHS):
            if any(days + change < 0 for days, change in zip(plan, day_changes)):
                continue
            shift = plan_net_displacement(list(day_changes), velocities)
            error = hypot(residual[0] - shift[0], residual[1] - shift[1])
            if error < best_error - 1e-9:
                best_error, best_changes = error, day_changes
        if best_changes is None:
            break
        plan = [days + change for days, change in zip(plan, best_changes)]
        shift = plan_net_displacement(list(best_changes), velocities)
        residual = (residual[0] - shift[0], residual[1] - shift[1])
    return plan


def plan_travel(
    displacement: Point,
    velocities: list[Point],
    predator_center_offset: Point | None = None,
) -> MovementPlan | None:
    """Whole-day plan that covers `displacement`, safest route first.

    Among the routes to every torus image of the destination, prefer the one
    spending the fewest days in the predator zone (when its center, given
    relative to the start, is known), then the one taking the fewest days.
    Returns None when no combination of currents can reach any torus image of
    the destination (currents all but parallel).
    """
    candidates = _fractional_plan_candidates(
        displacement, velocities, TORUS_IMAGE_RANGE
    ) or _fractional_plan_candidates(
        displacement, velocities, FALLBACK_TORUS_IMAGE_RANGE
    )
    if not candidates:
        return None
    fractional_days, image_displacement = _safest_then_fastest_candidate(
        candidates, velocities, predator_center_offset
    )
    rounded_plan = [round(days) for days in fractional_days]
    return _reduce_rounding_error(rounded_plan, velocities, image_displacement)


# ------------------------------------------------------------ loiter planning
def depth_best_aligned(velocities: list[Point], direction: Point) -> int:
    """Depth whose velocity has the largest projection onto ``direction``.

    This is the one-current case of the same request as ``plan_travel``: move
    along a chosen vector. Fleeing the predator uses it with the outward
    direction, or with the reversed entry velocity when the center is unknown.
    """
    return max(
        range(len(velocities)), key=lambda index: dot(velocities[index], direction)
    )


def days_to_leave_disk(
    offset_from_center: Point, velocity: Point, radius: float = ZONE_RADIUS
) -> float | None:
    """Days for a jellyfish inside the disk to reach the rim along ``velocity``.

    ``offset_from_center`` is the vector from the center to the jellyfish.
    Already outside the disk is 0 days. A velocity that never reaches the rim
    returns None.
    """
    along_x, along_y = offset_from_center
    velocity_x, velocity_y = velocity
    distance_squared = along_x * along_x + along_y * along_y
    radius_squared = radius * radius
    if distance_squared >= radius_squared:
        return 0.0
    speed_squared = velocity_x * velocity_x + velocity_y * velocity_y
    if speed_squared < 1e-12:
        return None
    twice_alignment = 2.0 * (along_x * velocity_x + along_y * velocity_y)
    inside = distance_squared - radius_squared
    discriminant = twice_alignment * twice_alignment - 4.0 * speed_squared * inside
    if discriminant < 0.0:
        return None
    root = sqrt(discriminant)
    # Inside the disk the roots have opposite signs. The positive one is the exit.
    days = (-twice_alignment + root) / (2.0 * speed_squared)
    if days < 0.0:
        days = (-twice_alignment - root) / (2.0 * speed_squared)
    if days < 0.0:
        return None
    return days


def depth_fastest_exit(
    velocities: list[Point],
    offset_from_center: Point,
    radius: float = ZONE_RADIUS,
) -> int | None:
    """Depth that reaches the outside of the disk in the fewest days.

    Ties go to the faster current. None when no velocity can leave.
    """
    best_index: int | None = None
    best_days = inf
    best_speed = -1.0
    for index, velocity in enumerate(velocities):
        days = days_to_leave_disk(offset_from_center, velocity, radius)
        if days is None:
            continue
        speed = hypot(*velocity)
        if days < best_days - 1e-9 or (
            abs(days - best_days) <= 1e-9 and speed > best_speed
        ):
            best_index, best_days, best_speed = index, days, speed
    return best_index


def depth_fastest(velocities: list[Point]) -> int:
    """Depth with the greatest speed. Used when the predator center is unknown."""
    return max(range(len(velocities)), key=lambda index: hypot(*velocities[index]))


def velocities_share_half_plane(velocities: list[Point]) -> bool:
    """True when every current points into some common half-plane.

    The jellyfish then cannot hover and cannot turn around: every route
    eventually follows the same road.
    """
    angles = [
        atan2(velocity[1], velocity[0])
        for velocity in velocities
        if hypot(*velocity) > 1e-9
    ]
    if len(angles) < 2:
        return True
    angles.sort()
    gaps = [angles[index + 1] - angles[index] for index in range(len(angles) - 1)]
    gaps.append(angles[0] + 2.0 * pi - angles[-1])
    return max(gaps) > pi - 1e-6


def depth_to_clear_disk(
    velocities: list[Point],
    predator_offset: Point,
    track_direction: Point,
    radius: float = ZONE_RADIUS,
    margin: float = GRAZE_MARGIN_KM,
) -> int | None:
    """Sideways depth that slides a one-way track out to the predator rim.

    ``predator_offset`` is the vector from the jellyfish to the predator
    center. ``track_direction`` is the road the jellyfish will actually ride.
    None when the track already misses by ``margin``, the disk is behind the
    jellyfish, or no current moves sideways fast enough to help.
    """
    length = hypot(*track_direction)
    if length < 1e-9:
        return None
    unit_x = track_direction[0] / length
    unit_y = track_direction[1] / length
    ahead = predator_offset[0] * unit_x + predator_offset[1] * unit_y
    if ahead <= 0.0:
        return None
    perpendicular_x = predator_offset[0] - ahead * unit_x
    perpendicular_y = predator_offset[1] - ahead * unit_y
    miss = hypot(perpendicular_x, perpendicular_y)
    if miss >= radius + margin:
        return None
    if miss < 1e-6:
        away = (-unit_y, unit_x)
    else:
        away = (-perpendicular_x / miss, -perpendicular_y / miss)
    best_index: int | None = None
    best_gain = MINIMUM_JOG_SPEED_KM_PER_DAY
    for index, velocity in enumerate(velocities):
        gain = dot(velocity, away)
        if gain > best_gain:
            best_index, best_gain = index, gain
    return best_index


def safe_hold_days(
    zone_offset: Point,
    predator_offset: Point | None,
    velocity: Point,
    horizon_days: int = 90,
) -> int:
    """Future days that start inside the zone and outside the predator.

    Offsets are vectors from the jellyfish to each center. The count stops at
    the first day that leaves the zone or enters the predator. Today is not
    counted: the engine has already sensed it.
    """
    safe_days = 0
    for day in range(1, horizon_days + 1):
        moved_x = day * velocity[0]
        moved_y = day * velocity[1]
        in_zone = (
            hypot(moved_x - zone_offset[0], moved_y - zone_offset[1]) <= ZONE_RADIUS
        )
        in_predator = predator_offset is not None and (
            hypot(moved_x - predator_offset[0], moved_y - predator_offset[1])
            <= ZONE_RADIUS
        )
        if in_zone and not in_predator:
            safe_days += 1
            continue
        break
    return safe_days


def depth_longest_safe_hold(
    velocities: list[Point],
    zone_offset: Point,
    predator_offset: Point | None,
) -> tuple[int, int]:
    """Depth that can wait the longest without entering the predator.

    Ties go to the slower current, so a safe wait also lingers to eat.
    """
    best_index = len(velocities) - 1
    best_days = -1
    best_speed = inf
    for index, velocity in enumerate(velocities):
        days = safe_hold_days(zone_offset, predator_offset, velocity)
        speed = hypot(*velocity)
        if days > best_days or (days == best_days and speed < best_speed):
            best_index, best_days, best_speed = index, days, speed
    return best_index, best_days


def safe_anchor(
    zone_center: Point,
    predator_center: Point | None,
    margin: float = MAXIMUM_LOITER_EXCURSION_KM,
) -> Point:
    """Point inside the zone to loiter at, outside the predator disk.

    The zone center is kept when the predator is at least one radius plus
    ``margin`` away, or when its center is unknown. Otherwise the anchor is
    the point of the shrunk zone disk farthest from the predator, pushed out
    to the zone rim if that is what it takes to leave the predator disk.
    """
    if predator_center is None:
        return zone_center
    away_from_predator = torus_displacement(predator_center, zone_center)
    distance = hypot(*away_from_predator)
    if distance >= ZONE_RADIUS + margin:
        return zone_center
    if distance < 1e-9:
        direction = (1.0, 0.0)
    else:
        direction = (
            away_from_predator[0] / distance,
            away_from_predator[1] / distance,
        )
    anchor = zone_center
    for reach in (max(ZONE_RADIUS - margin, 0.0), max(ZONE_RADIUS - 1.0, 0.0)):
        anchor = wrap_point(
            (
                zone_center[0] + direction[0] * reach,
                zone_center[1] + direction[1] * reach,
            )
        )
        if torus_distance(anchor, predator_center) > ZONE_RADIUS:
            return anchor
    return anchor


def plan_loiter(velocities: list[Point]) -> MovementPlan:
    """Repeating plan (1..20 days) with the least net drift per cycle.

    The path may never stray more than MAXIMUM_LOITER_EXCURSION_KM from where
    the cycle starts. Ties go to the shorter cycle. With degenerate currents
    this naturally falls back to riding the slowest current.
    """
    slowest_depth_only = [0] * (NUMBER_OF_DEPTHS - 1) + [1]
    best_plan = slowest_depth_only
    best_score = (float("inf"), 0)

    def search(depth_index: int, days_left: int, plan: list[int], position: Point):
        nonlocal best_plan, best_score
        if depth_index == NUMBER_OF_DEPTHS:
            total_days = sum(plan)
            if total_days == 0:
                return
            score = (round(hypot(*position), 6), total_days)
            if score < best_score:
                best_score, best_plan = score, list(plan)
            return
        velocity = velocities[depth_index]
        for leg_days in range(days_left + 1):
            leg_end = (
                position[0] + leg_days * velocity[0],
                position[1] + leg_days * velocity[1],
            )
            # The path is piecewise linear, so its farthest point is a leg end.
            if hypot(*leg_end) > MAXIMUM_LOITER_EXCURSION_KM:
                continue
            plan.append(leg_days)
            search(depth_index + 1, days_left - leg_days, plan, leg_end)
            plan.pop()

    search(0, MAXIMUM_LOITER_CYCLE_DAYS, [], (0.0, 0.0))
    return best_plan


def _maximum_leg_days_within_excursion(velocity: Point) -> int:
    speed = hypot(*velocity)
    if speed < 1e-6:
        return 0
    return int(MAXIMUM_LOITER_EXCURSION_KM // speed)


def plan_loiter_kernel(velocities: list[Point]) -> MovementPlan:
    """Shortest nonnegative integer cycle in the kernel of the velocity matrix.

    Net-zero drift is ``V d ≈ 0`` with ``d`` a nonnegative day count. Each leg
    is capped by the excursion limit, so the search stays a few hundred
    candidates. When every current lies in one half-plane, nothing cancels and
    the cycle is one day on the deepest current.
    """
    fallback: MovementPlan = [0] * (NUMBER_OF_DEPTHS - 1) + [1]
    limits = [_maximum_leg_days_within_excursion(velocity) for velocity in velocities]
    best_plan = fallback
    best_score = (float("inf"), 0)

    def excursion_allows(plan: MovementPlan) -> bool:
        position = (0.0, 0.0)
        for leg_days, velocity in zip(plan, velocities):
            for _ in range(leg_days):
                position = add_vectors(position, velocity)
                if hypot(*position) > MAXIMUM_LOITER_EXCURSION_KM + 1e-6:
                    return False
        return True

    for day_counts in product(*(range(limit + 1) for limit in limits)):
        plan = list(day_counts)
        if sum(plan) == 0 or not excursion_allows(plan):
            continue
        drift = hypot(*plan_net_displacement(plan, velocities))
        score = (round(drift, 6), sum(plan))
        if score < best_score:
            best_score, best_plan = score, plan
    return best_plan


@lru_cache(maxsize=128)
def _cached_loiter_plan(
    heading_steps_per_depth: tuple[int, ...], use_kernel: bool
) -> tuple[int, ...]:
    velocities = velocities_from_heading_steps(list(heading_steps_per_depth))
    plan = plan_loiter_kernel(velocities) if use_kernel else plan_loiter(velocities)
    return tuple(plan)


def plan_loiter_for_headings(
    heading_steps_per_depth: list[int], use_kernel: bool = False
) -> MovementPlan:
    """Loiter plan for stored headings.

    The search depends only on the currents, so the result is memoized (a
    pure-function cache, not per-jellyfish state). ``use_kernel`` selects the
    linear-algebra cycle instead of the bounded brute-force search.
    """
    return list(_cached_loiter_plan(tuple(heading_steps_per_depth), use_kernel))


# -------------------------------------------------------------- comb planning
def _main_normal(velocities: list[Point]) -> Point:
    """Unit vector perpendicular to the surface current."""
    main_velocity = velocities[0]
    main_speed = hypot(*main_velocity)
    if main_speed < 1e-9:
        return (0.0, 1.0)
    return (-main_velocity[1] / main_speed, main_velocity[0] / main_speed)


def secondary_depth_for_comb(
    velocities: list[Point], prefer_sign: float | None = None
) -> int:
    """Depth (other than surface) with the strongest sideways component.

    ``prefer_sign`` forces the lane to one side of the sweep. ``None`` keeps
    the historical choice: the largest absolute component, either sign.
    """
    normal = _main_normal(velocities)

    def perpendicular(depth_index: int) -> float:
        return dot(velocities[depth_index], normal)

    candidates = list(range(1, NUMBER_OF_DEPTHS))
    if prefer_sign is not None:
        same_side = [
            depth_index
            for depth_index in candidates
            if perpendicular(depth_index) * prefer_sign > 1e-6
        ]
        if same_side:
            return max(
                same_side, key=lambda depth_index: abs(perpendicular(depth_index))
            )
    return max(candidates, key=lambda depth_index: abs(perpendicular(depth_index)))


def _heuristic_comb_plan(
    velocities: list[Point], prefer_sign: float | None
) -> MovementPlan:
    secondary_depth = secondary_depth_for_comb(velocities, prefer_sign)
    secondary_speed = abs(dot(velocities[secondary_depth], _main_normal(velocities)))
    if secondary_speed * MAXIMUM_COMB_SECONDARY_DAYS <= COMB_LANE_SPACING_KM:
        secondary_days = MAXIMUM_COMB_SECONDARY_DAYS
    else:
        secondary_days = ceil(COMB_LANE_SPACING_KM / secondary_speed)
    plan = [0] * NUMBER_OF_DEPTHS
    plan[0] = COMB_MAIN_LEG_DAYS
    plan[secondary_depth] = secondary_days
    return plan


def plan_comb(
    velocities: list[Point],
    salt: int = 0,
    stagger: bool = False,
    use_solver: bool = False,
) -> MovementPlan:
    """Repeating grid-search plan: a long sweep, then a sideways lane change.

    Main leg: 25 days in the fastest (surface) current. Secondary leg: the
    other current with the largest speed perpendicular to the main one, ridden
    long enough to shift the next sweep by one lane spacing. With
    ``use_solver``, that sideways shift is a ``plan_travel`` to the lane
    offset (the same two-current solve as any other heading). ``stagger``
    sends half of the salts to each side of the sweep.
    """
    prefer_sign: float | None = None
    if stagger:
        prefer_sign = -1.0 if salt >= 128 else 1.0
    if use_solver:
        normal = _main_normal(velocities)
        sign = prefer_sign if prefer_sign is not None else 1.0
        offset = scale_vector(normal, COMB_LANE_SPACING_KM * sign)
        lane = plan_travel(offset, velocities)
        if lane is not None and 0 < sum(lane) <= MAXIMUM_COMB_SECONDARY_DAYS:
            plan = list(lane)
            plan[0] += COMB_MAIN_LEG_DAYS
            return plan
    return _heuristic_comb_plan(velocities, prefer_sign)


def plan_comb_prelude(velocities: list[Point], salt: int) -> MovementPlan:
    """Extra days on the sideways current before the first sweep.

    ``salt % 16`` spreads the starting flock across the lanes. The sign bit of
    the salt matches ``plan_comb(..., stagger=True)``.
    """
    prefer_sign = -1.0 if salt >= 128 else 1.0
    plan = [0] * NUMBER_OF_DEPTHS
    plan[secondary_depth_for_comb(velocities, prefer_sign)] = salt % 16
    return plan
