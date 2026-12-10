"""One-byte migration and station keeping for Group 4."""

from math import cos, radians

from core.constants import CURRENT_SPEEDS as _SPEEDS
from core.depth import Depth

_DEPTHS = tuple(Depth)
# Check adjacent fast and adjacent slow layers first, then the other four.
_PAIRS = tuple(
    (_DEPTHS[a], _DEPTHS[b])
    for a, b in ((0, 1), (2, 3), (0, 2), (1, 3), (1, 2), (0, 3))
)
_ALIGNED, _ONE_WAY = 255, 254
_PROBE = 128
_ANGLES = 126
_INSIDE = 4
SWEEP = {}


_DEFAULT_CONFIG = {
    "pair_order": (0, 1, 2, 3, 4, 5),
    "strict_drift_threshold_km_day": 0.8,
    "loose_drift_threshold_km_day": 4.4,
    "aligned_summer_start_day": 102,
    "aligned_summer_end_day": 165,
    "aligned_winter_start_day": 309,
    "oneway_summer_start_day": 48,
    "oneway_summer_end_day": 164,
    "oneway_winter_start_day": 258,
    "oneway_shallow_pulse_days": 14,
    "aligned_openwater_pulse_period": 32,
    "pair_route_switch_scale": 2200,
    "deep_pair_switch_probability": 0.008,
}


def _heading(s):
    # Reserve 254 and 255 for persistent modes. Codes 128..253 carry a
    # precise compass reading while the jellyfish is sampling a pair.
    return round(s.heading * _ANGLES / 360) % _ANGLES


def _survey(s, rng, config):
    day = s.day_of_year
    state = s.memory[0]
    if day == 1:
        s.memory[0] = _heading(s)
        return Depth.DEEP
    if day == 2:
        if state == _heading(s):
            s.memory[0] = _ALIGNED
            return None
        s.memory[0] = _PROBE
        return _PAIRS[0][0]

    if not _PROBE <= state < _ONE_WAY:
        return None

    # A fixed calendar identifies the pair, leaving seven bits for the first
    # compass reading. The second pass admits larger residual drift.
    step = day - 3
    pair = config["pair_order"][step // 2 % len(_PAIRS)]
    fast, slow = _PAIRS[pair]
    if step % 2 == 0:
        s.memory[0] = _PROBE + _heading(s)
        return slow

    angle = radians(s.heading - (state - _PROBE) * 360 / _ANGLES)
    duration = 1 / _SPEEDS[fast] + 1 / _SPEEDS[slow]
    bound = (
        config["strict_drift_threshold_km_day"]
        if step < 2 * len(_PAIRS)
        else config["loose_drift_threshold_km_day"]
    )
    if 2 * (1 + cos(angle)) < (bound * duration) ** 2:
        route = 0 if slow == Depth.DEEP else rng.randrange(4)
        s.memory[0] = ((pair + 1) << 3) | route
        return None
    if step == 4 * len(_PAIRS) - 1:
        s.memory[0] = _ONE_WAY
        return None
    return _PAIRS[(pair + 1) % len(_PAIRS)][0]


def choose_depth(s, rng):
    config = {**_DEFAULT_CONFIG, **SWEEP}
    day = s.day_of_year
    if s.year == 1 and day <= 2 + 4 * len(_PAIRS):
        probe = _survey(s, rng, config)
        if probe is not None:
            return probe
    state = s.memory[0]
    if s.in_predator_zone:
        return Depth.SURFACE
    breed = day > 180 and s.reproduction_capacity > 0
    inside = s.in_breeding_zone if breed else s.in_feeding_zone

    if state == _ALIGNED:
        # On a common surface/deep lane, each unnecessary lap can pass a
        # predator. Sprint for a limited part of summer and late winter.
        sprint = (
            config["aligned_summer_start_day"]
            <= day
            <= config["aligned_summer_end_day"]
            and not s.in_feeding_zone
        ) or (
            day >= config["aligned_winter_start_day"]
            and breed
            and not s.in_breeding_zone
        )
        open_water = not s.in_feeding_zone and not s.in_breeding_zone
        return (
            Depth.SURFACE
            if sprint
            or (open_water and day % config["aligned_openwater_pulse_period"] == 0)
            else Depth.DEEP
        )
    if state == _ONE_WAY:
        # Without a good holding pair, start the summer approach earlier.
        # Use shallow pulses in open water to explore neighboring lanes.
        search = config["oneway_summer_start_day"] <= day <= config[
            "oneway_summer_end_day"
        ] or (day >= config["oneway_winter_start_day"] and breed)
        open_water = not s.in_feeding_zone and not s.in_breeding_zone
        if search and not inside:
            return Depth.SURFACE
        return (
            Depth.SHALLOW
            if open_water and day % 32 < config["oneway_shallow_pulse_days"]
            else Depth.DEEP
        )

    # Bits 3..5 select the holding pair, bit 2 marks arrival, and bits
    # 0..1 select a cruise depth inherited by each newborn.
    fast, slow = _PAIRS[(state >> 3) - 1]
    route = state & 3
    if inside:
        if not state & _INSIDE:
            s.memory[0] = state | _INSIDE
            return _DEPTHS[route]
        period = 1 + int(_SPEEDS[fast] / _SPEEDS[slow])
        return fast if day % period == 0 else slow

    if state & _INSIDE:
        s.memory[0] = state & ~_INSIDE
    # Allow slow transverse routes enough time to cross the ocean. When a
    # deep counter-current is available, explore neighboring lanes sooner.
    elif rng.random() < (
        config["deep_pair_switch_probability"]
        if slow == Depth.DEEP
        else _SPEEDS[route] / config["pair_route_switch_scale"]
    ):
        route = rng.randrange(4)
        s.memory[0] = (state & ~3) | route
    return _DEPTHS[route]
