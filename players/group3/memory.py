"""Memory interface for group 3's jellyfish.

The rest of the player only ever sees `JellyfishMemory` (a plain data class).
`read_memory` / `write_memory` are the only code that touches the raw bytes.

All positions are relative to the starting position of the original ancestor
and wrapped onto [-500, 500) km per axis (see navigation.wrap_centered).
"""

from __future__ import annotations

import random
import struct
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import IntEnum
from functools import cache

NUMBER_OF_DEPTHS = 4
HEADING_STEPS_PER_CIRCLE = 1 << 16  # headings are stored as uint16 steps
MAXIMUM_INTERIOR_POINTS_PER_ZONE = 6
MAXIMUM_BORDER_SAMPLES = 4
# int16 coordinates: one unit is 0.1 km, which covers the torus with room to spare.
PACKED_COORDINATE_SCALE = 10.0
# 16-byte layout stores coordinates in 12-bit units of 0.25 km.
TINY_COORDINATE_SCALE = 4.0
PACKED64_BYTES = 64
PACKED32_BYTES = 32
PACKED16_BYTES = 16
PACKED8_BYTES = 8
PACKED4_BYTES = 4

Point = tuple[float, float]


class Mode(IntEnum):
    """What the jellyfish is currently trying to achieve."""

    DISCOVER_CURRENTS = 0  # originals, days 1-4: visit every depth once
    COMB_SEARCH = 1  # originals: sweep the ocean looking for the feeding zone
    AT_FEEDING = 2  # hold station in the feeding zone (wait / feed)
    TRAVEL_TO_BREEDING = 3
    AT_BREEDING = 4  # hold station in the breeding zone (wait / breed)
    TRAVEL_TO_FEEDING = 5


class ZoneIndex(IntEnum):
    """Index of each zone inside `JellyfishMemory.zones`."""

    FEEDING = 0
    BREEDING = 1
    PREDATOR = 2


@dataclass
class ZoneKnowledge:
    """Everything remembered about one circular zone."""

    was_inside_yesterday: bool = False
    # Estimated center, set once two usable border crossings were seen.
    center_known: bool = False
    center: Point = (0.0, 0.0)
    # Latest border crossing that has not been paired into a center yet.
    border_crossing_known: bool = False
    border_crossing_is_entry: bool = False
    border_crossing_point: Point = (0.0, 0.0)
    border_crossing_velocity: Point = (0.0, 0.0)
    # A few spread-out positions sensed inside the zone. They tell the two
    # mirror-image center candidates of a chord apart.
    interior_points: list[Point] = field(default_factory=list)
    # Border crossings for the least-squares center fit: (point, inward direction).
    border_samples: list[tuple[Point, Point]] = field(default_factory=list)


@dataclass
class JellyfishMemory:
    """Decoded view of the whole jellyfish memory."""

    is_initialized: bool = False  # False only for zeroed (day-1 original) memory
    mode: Mode = Mode.DISCOVER_CURRENTS

    # Dead-reckoned own position.
    position: Point = (0.0, 0.0)

    # Direction of the current at each depth, in uint16 steps of a circle.
    current_heading_known: list[bool] = field(
        default_factory=lambda: [False] * NUMBER_OF_DEPTHS
    )
    current_heading_steps: list[int] = field(
        default_factory=lambda: [0] * NUMBER_OF_DEPTHS
    )

    zones: list[ZoneKnowledge] = field(
        default_factory=lambda: [ZoneKnowledge() for _ in ZoneIndex]
    )

    # First position sensed inside the feeding zone: the travel target used
    # until the feeding zone center is known.
    feeding_entry_point_known: bool = False
    feeding_entry_point: Point = (0.0, 0.0)

    # Movement plan: days to spend at each depth, in depth order.
    plan_days_per_depth: list[int] = field(
        default_factory=lambda: [0] * NUMBER_OF_DEPTHS
    )
    current_day_in_plan: int = 0
    plan_repeats: bool = False  # comb / loiter plans repeat, travel plans run once
    travel_retry_count: int = 0

    # Own bookkeeping of eating, mirroring the engine (capacity is hidden in summer).
    lifetime_eat_days: int = 0
    summer_feed_days: int = 0

    # Per-original stagger salt. Offspring inherit it and do not redraw.
    salt: int = 0


# --------------------------------------------------------------- byte layout
@dataclass(frozen=True)
class FieldFormats:
    """How a memory size is laid out.

    ``tier`` selects the encoder. The struct codes are the float layout; the
    packed tiers quantize instead of using those codes.
    """

    tier: str
    flags: str = "I"
    small_integer: str = "B"
    heading: str = "H"
    day_count: str = "H"
    coordinate: str = "f"


FLOAT_FORMATS = FieldFormats(tier="float")
PACKED64_FORMATS = FieldFormats(tier="packed64", coordinate="h", heading="H")
PACKED32_FORMATS = FieldFormats(tier="packed32", flags="H", coordinate="h", heading="B")
PACKED16_FORMATS = FieldFormats(tier="packed16", flags="H", coordinate="h", heading="B")
PACKED8_FORMATS = FieldFormats(tier="packed8")
PACKED4_FORMATS = FieldFormats(tier="packed4")
FALLBACK_FORMATS = FieldFormats(tier="fallback")


def choose_field_formats(memory_size: int) -> FieldFormats:
    """Pick the densest layout that fits in ``memory_size``.

    64 bytes and up (but below the float layout) keep uint16 headings and
    int16 coordinates, including border scratch. 32 bytes quantizes headings
    to a byte and still stores both zone centers plus the predator. 16 bytes
    keeps headings, position, and the two zone centers. 8 bytes keeps a coarse
    position, sentinel headings, and the feeding anchor. 4 bytes keeps an even
    coarser position and headings plus the mode. Anything smaller is the
    bearing / route / sweep pack, which does not use this dataclass.
    """
    if memory_size >= _float_layout_size():
        return FLOAT_FORMATS
    if memory_size >= PACKED64_BYTES:
        return PACKED64_FORMATS
    if memory_size >= PACKED32_BYTES:
        return PACKED32_FORMATS
    if memory_size >= PACKED16_BYTES:
        return PACKED16_FORMATS
    if memory_size >= PACKED8_BYTES:
        return PACKED8_FORMATS
    if memory_size >= PACKED4_BYTES:
        return PACKED4_FORMATS
    return FALLBACK_FORMATS


def stores_movement_plan(memory_size: int) -> bool:
    """True when the layout persists plan days (float and 64-byte tiers)."""
    return choose_field_formats(memory_size).tier in ("float", "packed64")


def stores_salt(memory_size: int) -> bool:
    """16-byte memory has no room for the stagger salt."""
    return choose_field_formats(memory_size).tier in ("float", "packed64", "packed32")


FLAG_COUNT = 2 + NUMBER_OF_DEPTHS + 4 * len(ZoneIndex) + 1
# center, border crossing point, border crossing velocity, interior points
POINTS_PER_ZONE = 3 + MAXIMUM_INTERIOR_POINTS_PER_ZONE


@cache
def _build_struct(formats: FieldFormats) -> struct.Struct:
    """Fixed-order layout; must match _flatten_values / _restore_values."""
    layout = "<"
    layout += formats.flags
    layout += formats.small_integer * 2  # mode, travel_retry_count
    layout += formats.coordinate * 2  # position
    layout += formats.heading * NUMBER_OF_DEPTHS
    layout += formats.coordinate * (2 * POINTS_PER_ZONE * len(ZoneIndex))
    layout += formats.small_integer * len(ZoneIndex)  # interior point counts
    layout += formats.coordinate * 2  # feeding_entry_point
    layout += formats.day_count * NUMBER_OF_DEPTHS  # plan_days_per_depth
    layout += formats.day_count  # current_day_in_plan
    layout += formats.day_count * 2  # lifetime_eat_days, summer_feed_days
    layout += formats.small_integer  # salt
    layout += formats.small_integer * len(ZoneIndex)  # border sample counts
    layout += formats.coordinate * (4 * MAXIMUM_BORDER_SAMPLES * len(ZoneIndex))
    return struct.Struct(layout)


def _float_layout_size() -> int:
    return _build_struct(FLOAT_FORMATS).size


def required_memory_bytes(memory_size: int) -> int:
    """Bytes the chosen layout needs. The player falls back when this is larger."""
    formats = choose_field_formats(memory_size)
    if formats.tier == "float":
        return _float_layout_size()
    if formats.tier == "packed64":
        return PACKED64_BYTES
    if formats.tier == "packed32":
        return PACKED32_BYTES
    if formats.tier == "packed16":
        return PACKED16_BYTES
    if formats.tier == "packed8":
        return PACKED8_BYTES
    if formats.tier == "packed4":
        return PACKED4_BYTES
    return _float_layout_size()


def _collect_flags(state: JellyfishMemory) -> list[bool]:
    """All booleans in a fixed order (packed into one bitmask)."""
    flags = [state.is_initialized, state.plan_repeats]
    flags += state.current_heading_known
    for zone in state.zones:
        flags += [
            zone.was_inside_yesterday,
            zone.center_known,
            zone.border_crossing_known,
            zone.border_crossing_is_entry,
        ]
    flags.append(state.feeding_entry_point_known)
    return flags


def _pack_flags(flags: list[bool]) -> int:
    return sum(1 << bit for bit, is_set in enumerate(flags) if is_set)


def _unpack_flags(bitmask: int) -> list[bool]:
    return [bool(bitmask >> bit & 1) for bit in range(FLAG_COUNT)]


def _clamp_day_count(days: int) -> int:
    return max(0, min(0xFFFF, int(days)))


def _flatten_values(state: JellyfishMemory) -> list[int | float]:
    values: list[int | float] = [_pack_flags(_collect_flags(state))]
    values += [int(state.mode), min(0xFF, state.travel_retry_count)]
    values += state.position
    values += [
        steps % HEADING_STEPS_PER_CIRCLE for steps in state.current_heading_steps
    ]
    for zone in state.zones:
        values += zone.center
        values += zone.border_crossing_point
        values += zone.border_crossing_velocity
        stored_points = zone.interior_points[:MAXIMUM_INTERIOR_POINTS_PER_ZONE]
        unused_slots = MAXIMUM_INTERIOR_POINTS_PER_ZONE - len(stored_points)
        for interior_point in stored_points + [(0.0, 0.0)] * unused_slots:
            values += interior_point
    for zone in state.zones:
        values.append(min(len(zone.interior_points), MAXIMUM_INTERIOR_POINTS_PER_ZONE))
    values += state.feeding_entry_point
    values += [_clamp_day_count(days) for days in state.plan_days_per_depth]
    values.append(_clamp_day_count(state.current_day_in_plan))
    values += [
        _clamp_day_count(state.lifetime_eat_days),
        _clamp_day_count(state.summer_feed_days),
    ]
    values.append(state.salt % 256)
    for zone in state.zones:
        values.append(min(len(zone.border_samples), MAXIMUM_BORDER_SAMPLES))
    for zone in state.zones:
        stored_samples = list(zone.border_samples[:MAXIMUM_BORDER_SAMPLES])
        unused = MAXIMUM_BORDER_SAMPLES - len(stored_samples)
        stored_samples += [((0.0, 0.0), (0.0, 0.0))] * unused
        for border_point, border_velocity in stored_samples:
            values += border_point
            values += border_velocity
    return values


def _restore_values(values: tuple[int | float, ...]) -> JellyfishMemory:
    remaining = iter(values)

    def take_point() -> Point:
        return (float(next(remaining)), float(next(remaining)))

    def take_integers(count: int) -> list[int]:
        return [int(next(remaining)) for _ in range(count)]

    flags = iter(_unpack_flags(int(next(remaining))))
    state = JellyfishMemory()
    state.is_initialized = next(flags)
    state.plan_repeats = next(flags)
    state.current_heading_known = [next(flags) for _ in range(NUMBER_OF_DEPTHS)]

    state.mode = Mode(int(next(remaining)))
    state.travel_retry_count = int(next(remaining))
    state.position = take_point()
    state.current_heading_steps = take_integers(NUMBER_OF_DEPTHS)

    for zone in state.zones:
        zone.was_inside_yesterday = next(flags)
        zone.center_known = next(flags)
        zone.border_crossing_known = next(flags)
        zone.border_crossing_is_entry = next(flags)
        zone.center = take_point()
        zone.border_crossing_point = take_point()
        zone.border_crossing_velocity = take_point()
        zone.interior_points = [
            take_point() for _ in range(MAXIMUM_INTERIOR_POINTS_PER_ZONE)
        ]
    for zone in state.zones:
        interior_point_count = int(next(remaining))
        zone.interior_points = zone.interior_points[:interior_point_count]

    state.feeding_entry_point_known = next(flags)
    state.feeding_entry_point = take_point()
    state.plan_days_per_depth = take_integers(NUMBER_OF_DEPTHS)
    state.current_day_in_plan = int(next(remaining))
    state.lifetime_eat_days, state.summer_feed_days = take_integers(2)
    state.salt = int(next(remaining))
    sample_counts = take_integers(len(ZoneIndex))
    for zone, sample_count in zip(state.zones, sample_counts):
        samples = [(take_point(), take_point()) for _ in range(MAXIMUM_BORDER_SAMPLES)]
        zone.border_samples = samples[:sample_count]
    return state


# --------------------------------------------------------------- quantization
def _quantize_signed(value: float, scale: float, bits: int) -> int:
    """Nearest wrapped coordinate in ``scale`` units per km, signed ``bits`` wide."""
    from players.group3.navigation import wrap_centered

    limit = 1 << (bits - 1)
    units = round(wrap_centered(value) * scale)
    return max(-limit, min(limit - 1, units))


def _dequantize_signed(units: int, scale: float) -> float:
    from players.group3.navigation import wrap_centered

    return wrap_centered(units / scale)


def _quantize_heading(steps: int, bits: int) -> int:
    levels = 1 << bits
    return (
        (steps * levels + HEADING_STEPS_PER_CIRCLE // 2)
        // HEADING_STEPS_PER_CIRCLE
        % levels
    )


def _dequantize_heading(level: int, bits: int) -> int:
    levels = 1 << bits
    return (level * HEADING_STEPS_PER_CIRCLE) // levels


def _pack_bits(chunks: list[tuple[int, int]]) -> bytes:
    """Pack ``(value, width)`` chunks into bytes, most significant bits first."""
    accumulator = 0
    stored_bits = 0
    output = bytearray()
    for value, width in chunks:
        accumulator = (accumulator << width) | (value & ((1 << width) - 1))
        stored_bits += width
        while stored_bits >= 8:
            stored_bits -= 8
            output.append((accumulator >> stored_bits) & 0xFF)
            accumulator &= (1 << stored_bits) - 1 if stored_bits else 0
    if stored_bits:
        output.append((accumulator << (8 - stored_bits)) & 0xFF)
    return bytes(output)


def _unpack_bits(raw: bytes, widths: list[int]) -> list[int]:
    accumulator = 0
    stored_bits = 0
    cursor = 0
    values: list[int] = []
    for width in widths:
        while stored_bits < width:
            accumulator = (accumulator << 8) | raw[cursor]
            cursor += 1
            stored_bits += 8
        stored_bits -= width
        values.append((accumulator >> stored_bits) & ((1 << width) - 1))
        accumulator &= (1 << stored_bits) - 1 if stored_bits else 0
    return values


def _sign_extend(value: int, bits: int) -> int:
    if value & (1 << (bits - 1)):
        return value - (1 << bits)
    return value


# ------------------------------------------------------------- packed64 layout
# 62 bytes; a 64-byte jellyfish memory has two bytes of headroom.
_PACKED64 = struct.Struct("<I4BHH2h4H6h6h6b2h4B")


# Flag bits inside the packed64 uint32. Order matches _collect_flags plus nothing:
# the float layout's flag word is reused so both tiers share _pack_flags.
def _write_packed64(raw_memory: bytearray, state: JellyfishMemory) -> None:
    centers: list[int] = []
    borders: list[int] = []
    border_velocity: list[int] = []
    for zone in state.zones:
        centers += [
            _quantize_signed(coordinate, PACKED_COORDINATE_SCALE, 16)
            for coordinate in zone.center
        ]
        borders += [
            _quantize_signed(coordinate, PACKED_COORDINATE_SCALE, 16)
            for coordinate in zone.border_crossing_point
        ]
        border_velocity += [
            max(-128, min(127, round(component)))
            for component in zone.border_crossing_velocity
        ]
    _PACKED64.pack_into(
        raw_memory,
        0,
        _pack_flags(_collect_flags(state)),
        int(state.mode),
        min(0xFF, state.travel_retry_count),
        state.salt % 256,
        min(0xFF, state.summer_feed_days),
        _clamp_day_count(state.lifetime_eat_days),
        _clamp_day_count(state.current_day_in_plan),
        *[_quantize_signed(c, PACKED_COORDINATE_SCALE, 16) for c in state.position],
        *[steps % HEADING_STEPS_PER_CIRCLE for steps in state.current_heading_steps],
        *centers,
        *borders,
        *border_velocity,
        *[
            _quantize_signed(c, PACKED_COORDINATE_SCALE, 16)
            for c in state.feeding_entry_point
        ],
        *[_clamp_day_count(min(days, 255)) for days in state.plan_days_per_depth],
    )


def _samples_from_legacy_border(zone: ZoneKnowledge) -> None:
    """One persisted crossing becomes a sample whose second vector points inward."""
    if not zone.border_crossing_known:
        return
    from players.group3.navigation import inward_direction

    zone.border_samples = [
        (
            zone.border_crossing_point,
            inward_direction(
                zone.border_crossing_velocity, zone.border_crossing_is_entry
            ),
        )
    ]


def _read_packed64(raw_memory: bytearray) -> JellyfishMemory:
    unpacked = _PACKED64.unpack_from(raw_memory, 0)
    cursor = iter(unpacked)
    state = _restore_flag_word(int(next(cursor)))
    state.mode = Mode(int(next(cursor)))
    state.travel_retry_count = int(next(cursor))
    state.salt = int(next(cursor))
    state.summer_feed_days = int(next(cursor))
    state.lifetime_eat_days = int(next(cursor))
    state.current_day_in_plan = int(next(cursor))
    state.position = _take_scaled_pair(cursor, PACKED_COORDINATE_SCALE)
    state.current_heading_steps = [int(next(cursor)) for _ in range(NUMBER_OF_DEPTHS)]
    for zone in state.zones:
        zone.center = _take_scaled_pair(cursor, PACKED_COORDINATE_SCALE)
    for zone in state.zones:
        zone.border_crossing_point = _take_scaled_pair(cursor, PACKED_COORDINATE_SCALE)
    for zone in state.zones:
        zone.border_crossing_velocity = (float(next(cursor)), float(next(cursor)))
        _samples_from_legacy_border(zone)
    state.feeding_entry_point = _take_scaled_pair(cursor, PACKED_COORDINATE_SCALE)
    state.plan_days_per_depth = [int(next(cursor)) for _ in range(NUMBER_OF_DEPTHS)]
    return state


def _restore_flag_word(bitmask: int) -> JellyfishMemory:
    """Flags shared by the float layout and the 64-byte layout."""
    flags = iter(_unpack_flags(bitmask))
    state = JellyfishMemory()
    state.is_initialized = next(flags)
    state.plan_repeats = next(flags)
    state.current_heading_known = [next(flags) for _ in range(NUMBER_OF_DEPTHS)]
    for zone in state.zones:
        zone.was_inside_yesterday = next(flags)
        zone.center_known = next(flags)
        zone.border_crossing_known = next(flags)
        zone.border_crossing_is_entry = next(flags)
    state.feeding_entry_point_known = next(flags)
    return state


def _take_scaled_pair(cursor: Iterator[int], scale: float) -> Point:
    return (
        _dequantize_signed(int(next(cursor)), scale),
        _dequantize_signed(int(next(cursor)), scale),
    )


# ------------------------------------------------------------- packed32 layout
_PACKED32 = struct.Struct("<HBBHBB2h4B6h2h")

# Bits of the uint16 flag word.
_P32_INIT = 0
_P32_FEED_ENTRY = 1
_P32_HEADING = 2  # 4 bits
_P32_WAS_INSIDE = 6  # 3 bits
_P32_CENTER = 9  # 3 bits
_P32_BORDER = 12
_P32_BORDER_ENTRY = 13
_P32_BORDER_ZONE = 14  # 2 bits


def _pack_flags32(state: JellyfishMemory) -> int:
    bits = 0
    if state.is_initialized:
        bits |= 1 << _P32_INIT
    if state.feeding_entry_point_known:
        bits |= 1 << _P32_FEED_ENTRY
    for index, known in enumerate(state.current_heading_known):
        if known:
            bits |= 1 << (_P32_HEADING + index)
    for index, zone in enumerate(state.zones):
        if zone.was_inside_yesterday:
            bits |= 1 << (_P32_WAS_INSIDE + index)
        if zone.center_known:
            bits |= 1 << (_P32_CENTER + index)
    border_zone = next(
        (index for index, zone in enumerate(state.zones) if zone.border_crossing_known),
        None,
    )
    if border_zone is not None:
        bits |= 1 << _P32_BORDER
        if state.zones[border_zone].border_crossing_is_entry:
            bits |= 1 << _P32_BORDER_ENTRY
        bits |= border_zone << _P32_BORDER_ZONE
    return bits


def _border_depth(zone: ZoneKnowledge, headings: list[int]) -> int:
    """Depth whose stored heading best matches a remembered crossing velocity."""
    from players.group3.navigation import dot, velocities_from_heading_steps

    velocities = velocities_from_heading_steps(headings)
    return max(
        range(NUMBER_OF_DEPTHS),
        key=lambda index: dot(velocities[index], zone.border_crossing_velocity),
    )


def _write_packed32(raw_memory: bytearray, state: JellyfishMemory) -> None:
    slots: list[int] = []
    for zone_index, zone in enumerate(state.zones):
        if zone.center_known:
            point = zone.center
        elif zone_index == int(ZoneIndex.FEEDING) and state.feeding_entry_point_known:
            point = state.feeding_entry_point
        else:
            point = (0.0, 0.0)
        slots += [_quantize_signed(c, PACKED_COORDINATE_SCALE, 16) for c in point]
    border_zone = next(
        (zone for zone in state.zones if zone.border_crossing_known),
        None,
    )
    border_point = (
        border_zone.border_crossing_point if border_zone is not None else (0.0, 0.0)
    )
    border_depth = (
        _border_depth(border_zone, state.current_heading_steps)
        if border_zone is not None
        else 0
    )
    lifetime = min(state.lifetime_eat_days, 0x3FFF) | ((border_depth & 0x3) << 14)
    summer = min(state.summer_feed_days, 127)
    if state.plan_repeats:
        summer |= 0x80
    _PACKED32.pack_into(
        raw_memory,
        0,
        _pack_flags32(state),
        int(state.mode),
        state.salt % 256,
        lifetime,
        summer,
        min(255, state.current_day_in_plan),
        *[_quantize_signed(c, PACKED_COORDINATE_SCALE, 16) for c in state.position],
        *[_quantize_heading(steps, 8) for steps in state.current_heading_steps],
        *slots,
        *[_quantize_signed(c, PACKED_COORDINATE_SCALE, 16) for c in border_point],
    )


def _read_packed32(raw_memory: bytearray) -> JellyfishMemory:
    from players.group3.navigation import velocities_from_heading_steps

    unpacked = _PACKED32.unpack_from(raw_memory, 0)
    cursor = iter(unpacked)
    bits = int(next(cursor))
    state = JellyfishMemory()
    state.is_initialized = bool(bits & (1 << _P32_INIT))
    state.feeding_entry_point_known = bool(bits & (1 << _P32_FEED_ENTRY))
    state.current_heading_known = [
        bool(bits & (1 << (_P32_HEADING + index))) for index in range(NUMBER_OF_DEPTHS)
    ]
    state.mode = Mode(int(next(cursor)))
    state.salt = int(next(cursor))
    lifetime_word = int(next(cursor))
    state.lifetime_eat_days = lifetime_word & 0x3FFF
    border_depth = (lifetime_word >> 14) & 0x3
    summer_word = int(next(cursor))
    state.summer_feed_days = summer_word & 0x7F
    state.plan_repeats = bool(summer_word & 0x80)
    state.current_day_in_plan = int(next(cursor))
    state.position = _take_scaled_pair(cursor, PACKED_COORDINATE_SCALE)
    state.current_heading_steps = [
        _dequantize_heading(int(next(cursor)), 8) for _ in range(NUMBER_OF_DEPTHS)
    ]
    slot_points = [
        _take_scaled_pair(cursor, PACKED_COORDINATE_SCALE) for _ in ZoneIndex
    ]
    border_point = _take_scaled_pair(cursor, PACKED_COORDINATE_SCALE)
    for index, zone in enumerate(state.zones):
        zone.was_inside_yesterday = bool(bits & (1 << (_P32_WAS_INSIDE + index)))
        zone.center_known = bool(bits & (1 << (_P32_CENTER + index)))
        if zone.center_known:
            zone.center = slot_points[index]
    if (
        state.feeding_entry_point_known
        and not state.zones[ZoneIndex.FEEDING].center_known
    ):
        state.feeding_entry_point = slot_points[int(ZoneIndex.FEEDING)]
    if bits & (1 << _P32_BORDER):
        border_zone_index = (bits >> _P32_BORDER_ZONE) & 0x3
        if border_zone_index < len(state.zones):
            zone = state.zones[border_zone_index]
            zone.border_crossing_known = True
            zone.border_crossing_is_entry = bool(bits & (1 << _P32_BORDER_ENTRY))
            zone.border_crossing_point = border_point
            velocities = velocities_from_heading_steps(state.current_heading_steps)
            zone.border_crossing_velocity = velocities[border_depth]
            _samples_from_legacy_border(zone)
    return state


# ------------------------------------------------------------- packed16 layout
_P16_INIT = 0
_P16_MODE = 1  # 3 bits
_P16_MATURE = 4
_P16_FEED_CENTER = 5
_P16_BREED_CENTER = 6
_P16_WAS_FEED = 7
_P16_WAS_BREED = 8
_P16_WAS_PRED = 9
_P16_HEADING_COUNT = 10  # 3 bits, 0..4
_P16_PLAN_REPEATS = 13
_P16_FEED_ENTRY = 14


def _write_packed16(raw_memory: bytearray, state: JellyfishMemory) -> None:
    heading_count = 0
    for known in state.current_heading_known:
        if not known:
            break
        heading_count += 1
    mature = state.lifetime_eat_days >= 30
    bits = 0
    if state.is_initialized:
        bits |= 1 << _P16_INIT
    bits |= (int(state.mode) & 0x7) << _P16_MODE
    if mature:
        bits |= 1 << _P16_MATURE
    if state.zones[ZoneIndex.FEEDING].center_known:
        bits |= 1 << _P16_FEED_CENTER
    if state.zones[ZoneIndex.BREEDING].center_known:
        bits |= 1 << _P16_BREED_CENTER
    if state.zones[ZoneIndex.FEEDING].was_inside_yesterday:
        bits |= 1 << _P16_WAS_FEED
    if state.zones[ZoneIndex.BREEDING].was_inside_yesterday:
        bits |= 1 << _P16_WAS_BREED
    if state.zones[ZoneIndex.PREDATOR].was_inside_yesterday:
        bits |= 1 << _P16_WAS_PRED
    bits |= (heading_count & 0x7) << _P16_HEADING_COUNT
    if state.plan_repeats:
        bits |= 1 << _P16_PLAN_REPEATS
    if state.feeding_entry_point_known:
        bits |= 1 << _P16_FEED_ENTRY
    counter = (
        min(state.summer_feed_days, 255) if mature else min(state.lifetime_eat_days, 30)
    )
    feeding_point = state.zones[ZoneIndex.FEEDING].center
    if (
        not state.zones[ZoneIndex.FEEDING].center_known
        and state.feeding_entry_point_known
    ):
        feeding_point = state.feeding_entry_point
    coordinates = [
        _quantize_signed(component, TINY_COORDINATE_SCALE, 12)
        for point in (
            state.position,
            feeding_point,
            state.zones[ZoneIndex.BREEDING].center,
        )
        for component in point
    ]
    headings = [_quantize_heading(steps, 6) for steps in state.current_heading_steps]
    raw_memory[0] = bits & 0xFF
    raw_memory[1] = (bits >> 8) & 0xFF
    raw_memory[2] = counter & 0xFF
    raw_memory[3] = min(255, state.current_day_in_plan) & 0xFF
    raw_memory[4:7] = _pack_bits([(level, 6) for level in headings])
    raw_memory[7:16] = _pack_bits([(value & 0xFFF, 12) for value in coordinates])


def _read_packed16(raw_memory: bytearray) -> JellyfishMemory:
    bits = raw_memory[0] | (raw_memory[1] << 8)
    state = JellyfishMemory()
    state.is_initialized = bool(bits & (1 << _P16_INIT))
    state.mode = Mode((bits >> _P16_MODE) & 0x7)
    mature = bool(bits & (1 << _P16_MATURE))
    state.zones[ZoneIndex.FEEDING].center_known = bool(bits & (1 << _P16_FEED_CENTER))
    state.zones[ZoneIndex.BREEDING].center_known = bool(bits & (1 << _P16_BREED_CENTER))
    state.zones[ZoneIndex.FEEDING].was_inside_yesterday = bool(
        bits & (1 << _P16_WAS_FEED)
    )
    state.zones[ZoneIndex.BREEDING].was_inside_yesterday = bool(
        bits & (1 << _P16_WAS_BREED)
    )
    state.zones[ZoneIndex.PREDATOR].was_inside_yesterday = bool(
        bits & (1 << _P16_WAS_PRED)
    )
    heading_count = (bits >> _P16_HEADING_COUNT) & 0x7
    state.plan_repeats = bool(bits & (1 << _P16_PLAN_REPEATS))
    state.feeding_entry_point_known = bool(bits & (1 << _P16_FEED_ENTRY))
    counter = raw_memory[2]
    if mature:
        state.lifetime_eat_days = 30 + counter
        state.summer_feed_days = counter
    else:
        state.lifetime_eat_days = counter
        state.summer_feed_days = 0
    state.current_day_in_plan = raw_memory[3]
    heading_levels = _unpack_bits(bytes(raw_memory[4:7]), [6, 6, 6, 6])
    state.current_heading_steps = [
        _dequantize_heading(level, 6) for level in heading_levels
    ]
    state.current_heading_known = [
        index < heading_count for index in range(NUMBER_OF_DEPTHS)
    ]
    coordinates = [
        _sign_extend(value, 12)
        for value in _unpack_bits(bytes(raw_memory[7:16]), [12] * 6)
    ]
    state.position = (
        _dequantize_signed(coordinates[0], TINY_COORDINATE_SCALE),
        _dequantize_signed(coordinates[1], TINY_COORDINATE_SCALE),
    )
    feeding_point = (
        _dequantize_signed(coordinates[2], TINY_COORDINATE_SCALE),
        _dequantize_signed(coordinates[3], TINY_COORDINATE_SCALE),
    )
    breeding_point = (
        _dequantize_signed(coordinates[4], TINY_COORDINATE_SCALE),
        _dequantize_signed(coordinates[5], TINY_COORDINATE_SCALE),
    )
    if state.zones[ZoneIndex.FEEDING].center_known:
        state.zones[ZoneIndex.FEEDING].center = feeding_point
    elif state.feeding_entry_point_known:
        state.feeding_entry_point = feeding_point
    if state.zones[ZoneIndex.BREEDING].center_known:
        state.zones[ZoneIndex.BREEDING].center = breeding_point
    return state


# --------------------------------------------------------- packed8 / packed4
def _encode_ocean_bin(value: float, bits: int, rng: random.Random | None) -> int:
    """Quantize a centered coordinate onto ``2**bits`` ocean bins.

    A value that already sits on a bin center is stored exactly. Otherwise a
    random number generator rounds stochastically, so the snap does not drift
    one way. Without a generator the nearest bin is used.
    """
    from math import floor

    from players.group3.navigation import HALF_OCEAN_SIZE, OCEAN_SIZE, wrap_centered

    bins = 1 << bits
    scaled = (wrap_centered(value) + HALF_OCEAN_SIZE) / OCEAN_SIZE * bins
    nearest = round(scaled)
    if rng is None or abs(scaled - nearest) < 1e-6:
        return nearest % bins
    return floor(scaled + rng.random()) % bins


def _decode_ocean_bin(raw: int, bits: int) -> float:
    from players.group3.navigation import HALF_OCEAN_SIZE, OCEAN_SIZE, wrap_centered

    bins = 1 << bits
    return wrap_centered(raw / bins * OCEAN_SIZE - HALF_OCEAN_SIZE)


def _encode_heading_sentinel(steps: int, bits: int, known: bool) -> int:
    """0 means unseen. The other ``2**bits - 1`` codes are equal compass bins."""
    if not known:
        return 0
    levels = (1 << bits) - 1
    bin_index = (
        (steps * levels + HEADING_STEPS_PER_CIRCLE // 2)
        // HEADING_STEPS_PER_CIRCLE
        % levels
    )
    return bin_index + 1


def _decode_heading_sentinel(code: int, bits: int) -> tuple[int, bool]:
    if code == 0:
        return 0, False
    levels = (1 << bits) - 1
    return ((code - 1) * HEADING_STEPS_PER_CIRCLE) // levels, True


def _eat_counter_fields(state: JellyfishMemory) -> tuple[bool, int]:
    """Mature flag and the 7-bit counter shared by the 8-byte layout."""
    mature = state.lifetime_eat_days >= 30
    counter = state.summer_feed_days if mature else state.lifetime_eat_days
    return mature, min(127, max(0, counter))


def _apply_eat_counter(state: JellyfishMemory, mature: bool, counter: int) -> None:
    if mature:
        state.lifetime_eat_days = 30 + counter
        state.summer_feed_days = counter
    else:
        state.lifetime_eat_days = counter
        state.summer_feed_days = 0


def _write_packed8(
    raw_memory: bytearray,
    state: JellyfishMemory,
    rng: random.Random | None,
    predator_instead: bool,
) -> None:
    """64 bits: position, sentinel headings, one anchor, mode, eat counter.

    The anchor is the feeding entry point. ``predator_instead`` stores the
    predator center in those bits so the camp can sit on ``safe_anchor``.
    A zero word stays the uninitialized original.
    """
    mature, counter = _eat_counter_fields(state)
    if predator_instead:
        zone = state.zones[ZoneIndex.PREDATOR]
        anchor = zone.center if zone.center_known else (0.0, 0.0)
        anchor_known = zone.center_known
    else:
        anchor = (
            state.feeding_entry_point if state.feeding_entry_point_known else (0.0, 0.0)
        )
        anchor_known = state.feeding_entry_point_known
    word = _encode_ocean_bin(state.position[0], 8, rng)
    word |= _encode_ocean_bin(state.position[1], 8, rng) << 8
    for index, (steps, known) in enumerate(
        zip(state.current_heading_steps, state.current_heading_known)
    ):
        code = _encode_heading_sentinel(steps, 6, known)
        word |= code << (16 + 6 * index)
    word |= _encode_ocean_bin(anchor[0], 6, rng) << 40
    word |= _encode_ocean_bin(anchor[1], 6, rng) << 46
    if anchor_known:
        word |= 1 << 52
    word |= (int(state.mode) & 0x7) << 53
    if mature:
        word |= 1 << 56
    word |= (counter & 0x7F) << 57
    raw_memory[:PACKED8_BYTES] = word.to_bytes(PACKED8_BYTES, "little")


def _read_packed8(raw_memory: bytearray, predator_instead: bool) -> JellyfishMemory:
    word = int.from_bytes(raw_memory[:PACKED8_BYTES], "little")
    if word == 0:
        return JellyfishMemory()
    state = JellyfishMemory(is_initialized=True)
    state.position = (
        _decode_ocean_bin(word & 0xFF, 8),
        _decode_ocean_bin((word >> 8) & 0xFF, 8),
    )
    steps: list[int] = []
    known: list[bool] = []
    for index in range(NUMBER_OF_DEPTHS):
        code = (word >> (16 + 6 * index)) & 0x3F
        heading_steps, heading_known = _decode_heading_sentinel(code, 6)
        steps.append(heading_steps)
        known.append(heading_known)
    state.current_heading_steps = steps
    state.current_heading_known = known
    anchor = (
        _decode_ocean_bin((word >> 40) & 0x3F, 6),
        _decode_ocean_bin((word >> 46) & 0x3F, 6),
    )
    if word & (1 << 52):
        if predator_instead:
            zone = state.zones[ZoneIndex.PREDATOR]
            zone.center_known = True
            zone.center = anchor
        else:
            state.feeding_entry_point_known = True
            state.feeding_entry_point = anchor
    mode_value = (word >> 53) & 0x7
    state.mode = Mode(mode_value if mode_value <= int(Mode.TRAVEL_TO_FEEDING) else 0)
    _apply_eat_counter(state, bool(word & (1 << 56)), (word >> 57) & 0x7F)
    return state


def _write_packed4(
    raw_memory: bytearray, state: JellyfishMemory, rng: random.Random | None
) -> None:
    """32 bits: 6-bit position, 4-bit sentinel headings, 3-bit mode.

    There is no feeding coordinate. Home is the origin, and leaving the
    feeding zone starts the comb again.
    """
    word = _encode_ocean_bin(state.position[0], 6, rng)
    word |= _encode_ocean_bin(state.position[1], 6, rng) << 6
    for index, (steps, known) in enumerate(
        zip(state.current_heading_steps, state.current_heading_known)
    ):
        code = _encode_heading_sentinel(steps, 4, known)
        word |= code << (12 + 4 * index)
    word |= (int(state.mode) & 0x7) << 28
    raw_memory[:PACKED4_BYTES] = word.to_bytes(PACKED4_BYTES, "little")


def _read_packed4(raw_memory: bytearray) -> JellyfishMemory:
    word = int.from_bytes(raw_memory[:PACKED4_BYTES], "little")
    if word == 0:
        return JellyfishMemory()
    state = JellyfishMemory(is_initialized=True)
    state.position = (
        _decode_ocean_bin(word & 0x3F, 6),
        _decode_ocean_bin((word >> 6) & 0x3F, 6),
    )
    steps: list[int] = []
    known: list[bool] = []
    for index in range(NUMBER_OF_DEPTHS):
        code = (word >> (12 + 4 * index)) & 0xF
        heading_steps, heading_known = _decode_heading_sentinel(code, 4)
        steps.append(heading_steps)
        known.append(heading_known)
    state.current_heading_steps = steps
    state.current_heading_known = known
    mode_value = (word >> 28) & 0x7
    state.mode = Mode(mode_value if mode_value <= int(Mode.TRAVEL_TO_FEEDING) else 0)
    return state


# ------------------------------------------------------------ public interface
def read_memory(raw_memory: bytearray, chart_predator: bool = False) -> JellyfishMemory:
    """Decode the raw bytes. Zeroed memory decodes to ``is_initialized=False``."""
    tier = choose_field_formats(len(raw_memory)).tier
    if tier == "float":
        layout = _build_struct(FLOAT_FORMATS)
        return _restore_values(layout.unpack_from(raw_memory, 0))
    if tier == "packed64":
        return _read_packed64(raw_memory)
    if tier == "packed32":
        return _read_packed32(raw_memory)
    if tier == "packed16":
        return _read_packed16(raw_memory)
    if tier == "packed8":
        return _read_packed8(raw_memory, chart_predator)
    if tier == "packed4":
        return _read_packed4(raw_memory)
    return JellyfishMemory()


def write_memory(
    raw_memory: bytearray,
    state: JellyfishMemory,
    rng: random.Random | None = None,
    chart_predator: bool = False,
) -> None:
    """Encode ``state`` into the raw bytes in place (length never changes)."""
    tier = choose_field_formats(len(raw_memory)).tier
    if tier == "float":
        layout = _build_struct(FLOAT_FORMATS)
        layout.pack_into(raw_memory, 0, *_flatten_values(state))
    elif tier == "packed64":
        _write_packed64(raw_memory, state)
    elif tier == "packed32":
        _write_packed32(raw_memory, state)
    elif tier == "packed16":
        _write_packed16(raw_memory, state)
    elif tier == "packed8":
        _write_packed8(raw_memory, state, rng, chart_predator)
    elif tier == "packed4":
        _write_packed4(raw_memory, state, rng)
