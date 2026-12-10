"""Prefix memory packer.

Byte 0 is the one-byte shuttle. Each later field is appended, so a jellyfish
with N bytes is a prefix of one with N+1 bytes. A field is present only when
its last bit fits. Absent fields decode as the smaller policy's defaults.
"""

from __future__ import annotations

# (name, width). Widths are bits. Order is the prefix order.
_FIELDS: list[tuple[str, int]] = [
    # Byte 1-2: school mark, eat counter, mode. The geometric machine needs
    # the eat counter to survive a day boundary.
    # 1 paces, 2 steers. 0 is unset, so a test that never flips the coin stays
    # on the machine once the school is assigned.
    ("cruise_feed", 2),
    ("mature", 1),
    # Five bits counts the 30 days to mature and three offspring after that.
    ("eat_count", 5),
    ("mode", 3),
    ("init", 1),
    # Position at ~0.06 km. The heavy overlap paces once its headings match,
    # and the finer fix is what keeps the 16-byte machine on every heavy seed.
    ("pos_x14", 14),
    ("pos_y14", 14),
    # ~11 degree headings. 45-degree bins miss the heavy-overlap commute.
    ("head0", 5),
    ("head1", 5),
    ("head2", 5),
    ("head3", 5),
    ("head_known", 4),
    # The heavy overlap puts both zone centers inside the predator. The camp
    # steps off that disk once this center fits, which is byte 10.
    ("pred_x", 4),
    ("pred_y", 4),
    ("pred_known", 1),
    # Feeding anchor and degree headings. The shuttle nibbles that used to
    # sit here are unused by the machine and live at the tail.
    ("feed_known", 1),
    ("feed_x", 4),
    ("feed_y", 4),
    ("head8_0", 8),
    ("head8_1", 8),
    ("head8_2", 8),
    ("head8_3", 8),
    # Stored commute, then 0.1 km centers. These three shuttle fields pad the
    # plan past byte 16, so a 16-byte jellyfish still times its comb from age.
    # A 0.1 km position before these centers drops classic; the 14-bit fix
    # stays until the floats.
    ("patience", 4),
    ("quadrant", 2),
    ("quadrant_known", 1),
    ("plan0", 8),
    ("plan1", 8),
    ("plan2", 8),
    ("plan3", 8),
    ("plan_cursor", 8),
    ("plan_repeats", 1),
    ("feed_x16", 16),
    ("feed_y16", 16),
    ("breed_x16", 16),
    ("breed_y16", 16),
    ("breed_known", 1),
    ("pred_x16", 16),
    ("pred_y16", 16),
    ("was_feed", 1),
    ("was_breed", 1),
    ("was_pred", 1),
    ("salt", 8),
    ("eat_life", 8),
    ("eat_summer", 8),
    ("head16_0", 16),
    ("head16_1", 16),
    ("head16_2", 16),
    ("head16_3", 16),
    ("border1_x", 16),
    ("border1_y", 16),
    ("border_known", 1),
    ("border_zone", 2),
    ("sample2_x", 16),
    ("sample2_y", 16),
    ("sample2_known", 1),
    ("pos_xf", 32),
    ("pos_yf", 32),
    ("feed_xf", 32),
    ("feed_yf", 32),
    ("breed_xf", 32),
    ("breed_yf", 32),
    ("pred_xf", 32),
    ("pred_yf", 32),
]

for _zone in range(3):
    _FIELDS.extend(
        [
            (f"tab_linger{_zone}", 8),
            (f"tab_entry{_zone}", 8),
            (f"tab_exit{_zone}", 8),
            (f"tab_brake{_zone}", 2),
            (f"tab_known{_zone}", 1),
        ]
    )

# The machine never reads these. They stay in the prefix so a round trip
# still keeps them once the commute, the centers, and the float fix fit.
_FIELDS.extend(
    [
        ("cruise_breed", 2),
        ("brake", 2),
        ("linger", 6),
        ("chord", 6),
        ("chord_known", 1),
        ("chord_goal", 1),
        ("been_inside", 1),
        ("predator_exit", 1),
        ("trip", 6),
        ("trip_known", 1),
        ("pred_bearing", 3),
        ("pred_bearing_known", 1),
        ("disagree", 8),
        ("breed_x", 4),
        ("breed_y", 4),
    ]
)

FIELDS: tuple[tuple[str, int], ...] = tuple(_FIELDS)

_OFFSETS: dict[str, tuple[int, int]] = {}
_cursor = 0
for _name, _width in FIELDS:
    _OFFSETS[_name] = (_cursor, _width)
    _cursor += _width
TOTAL_BITS = _cursor


def field_present(memory_size: int, name: str) -> bool:
    """True when ``name`` fits in the first ``memory_size`` bytes."""
    offset = _OFFSETS.get(name)
    if offset is None:
        return False
    start, width = offset
    return start + width <= memory_size * 8


def minimum_bytes(name: str) -> int:
    """Smallest memory size that stores ``name``."""
    start, width = _OFFSETS[name]
    return (start + width + 7) // 8


def read_ints(raw: bytearray, memory_size: int | None = None) -> dict[str, int]:
    """Decode every field that fits. Missing names are absent, not defaulted."""
    size = len(raw) if memory_size is None else memory_size
    total = size * 8
    if not raw or total <= 0:
        return {}
    nbytes = min(len(raw), (total + 7) // 8)
    bits = int.from_bytes(raw[:nbytes], "little")
    values: dict[str, int] = {}
    for name, width in FIELDS:
        start, _width = _OFFSETS[name]
        if start + width > total:
            break
        values[name] = (bits >> start) & ((1 << width) - 1)
    return values


def write_ints(raw: bytearray, values: dict[str, int], memory_size: int | None = None) -> None:
    """Write present fields. Bits past the logical size, and unused high bits, stay."""
    size = len(raw) if memory_size is None else memory_size
    total = min(size, len(raw)) * 8
    bits = 0
    used = 0
    for name, width in FIELDS:
        start, _width = _OFFSETS[name]
        if start + width > total:
            break
        mask = (1 << width) - 1
        bits |= (int(values.get(name, 0)) & mask) << start
        used = start + width
    if used <= 0:
        return
    nbytes = (used + 7) // 8
    encoded = bits.to_bytes(nbytes, "little")
    if used % 8:
        keep = (1 << (used % 8)) - 1
        raw[nbytes - 1] = (raw[nbytes - 1] & ~keep) | encoded[nbytes - 1]
        raw[: nbytes - 1] = encoded[: nbytes - 1]
    else:
        raw[:nbytes] = encoded
