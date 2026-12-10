"""Tests for the memory interface (dataclass <-> raw bytes)."""

import pytest

from players.group3.layout import field_present, minimum_bytes
from players.group3.memory import (
    JellyfishMemory,
    Mode,
    ZoneIndex,
    read_memory,
    required_memory_bytes,
    write_memory,
)

MEMORY_SIZE = 1024


def test_layout_fits_in_maximum_memory():
    assert required_memory_bytes(MEMORY_SIZE) <= MEMORY_SIZE


def test_zeroed_memory_reads_as_uninitialized():
    state = read_memory(bytearray(MEMORY_SIZE))
    assert not state.is_initialized
    assert state.mode == Mode.DISCOVER_CURRENTS
    assert not any(state.current_heading_known)
    assert not any(zone.center_known for zone in state.zones)


def test_round_trip_preserves_every_field():
    state = JellyfishMemory(
        is_initialized=True,
        mode=Mode.TRAVEL_TO_FEEDING,
        position=(-123.5, 456.25),
        current_heading_known=[True, False, True, True],
        current_heading_steps=[1, 65535, 32768, 12345],
        feeding_entry_point_known=True,
        feeding_entry_point=(10.0, -20.0),
        plan_days_per_depth=[25, 0, 17, 40],
        current_day_in_plan=41,
        plan_repeats=True,
        lifetime_eat_days=95,
        summer_feed_days=60,
        cruise_feed=1,
        cruise_breed=2,
        brake=3,
        patience=7,
        chord_days=12,
        chord_known=True,
    )
    breeding = state.zones[ZoneIndex.BREEDING]
    breeding.was_inside_yesterday = True
    breeding.center_known = True
    breeding.center = (-499.5, 499.5)
    predator = state.zones[ZoneIndex.PREDATOR]
    predator.center_known = True
    predator.center = (1.5, 2.5)

    raw_memory = bytearray(MEMORY_SIZE)
    write_memory(raw_memory, state)
    restored = read_memory(raw_memory)
    assert restored.is_initialized
    assert restored.mode == Mode.TRAVEL_TO_FEEDING
    assert restored.position == pytest.approx(state.position, abs=1e-4)
    assert restored.current_heading_known == [True, False, True, True]
    assert restored.current_heading_steps[0] == 1
    assert restored.current_heading_steps[2] == 32768
    assert restored.current_heading_steps[3] == 12345
    assert restored.feeding_entry_point == pytest.approx((10.0, -20.0), abs=1e-4)
    assert restored.plan_days_per_depth == [25, 0, 17, 40]
    assert restored.current_day_in_plan == 41
    assert restored.plan_repeats
    assert restored.lifetime_eat_days == 95
    assert restored.summer_feed_days == 60
    assert restored.cruise_feed == 1 and restored.brake == 3
    assert restored.patience == 7
    assert restored.chord_known and restored.chord_days == 12
    assert restored.zones[ZoneIndex.BREEDING].was_inside_yesterday
    assert restored.zones[ZoneIndex.BREEDING].center == pytest.approx((-499.5, 499.5))
    assert restored.zones[ZoneIndex.PREDATOR].center == pytest.approx((1.5, 2.5))


def test_position_survives_float32_storage():
    state = JellyfishMemory(is_initialized=True, position=(123.456789, -0.000123))
    raw_memory = bytearray(MEMORY_SIZE)
    write_memory(raw_memory, state)
    assert read_memory(raw_memory).position == pytest.approx(state.position, abs=1e-4)


def _populated_state() -> JellyfishMemory:
    """Values that land on every packed grid (0.1 km, 0.25 km, and heading steps)."""
    state = JellyfishMemory(
        is_initialized=True,
        mode=Mode.AT_FEEDING,
        position=(10.0, -20.0),
        current_heading_known=[True, True, True, True],
        # Multiples of 65536/64 so 6-bit, 8-bit, and 16-bit headings agree.
        current_heading_steps=[0, 16384, 32768, 49152],
        feeding_entry_point_known=True,
        feeding_entry_point=(1.0, 2.0),
        plan_days_per_depth=[25, 0, 10, 1],
        current_day_in_plan=3,
        plan_repeats=True,
        lifetime_eat_days=40,
        summer_feed_days=12,
        salt=9,
    )
    state.zones[ZoneIndex.FEEDING].center_known = True
    state.zones[ZoneIndex.FEEDING].center = (100.0, -50.0)
    state.zones[ZoneIndex.BREEDING].center_known = True
    state.zones[ZoneIndex.BREEDING].center = (-80.0, 40.0)
    state.zones[ZoneIndex.PREDATOR].center_known = True
    state.zones[ZoneIndex.PREDATOR].center = (5.0, 6.0)
    return state


def _assert_idempotent(memory_size: int) -> JellyfishMemory:
    raw_memory = bytearray(memory_size)
    write_memory(raw_memory, _populated_state())
    restored = read_memory(raw_memory)
    again = bytearray(memory_size)
    write_memory(again, restored)
    assert again == raw_memory
    assert read_memory(again) == restored
    return restored


@pytest.mark.parametrize("memory_size", [64, 32, 16])
def test_packed_layouts_round_trip_on_their_grid(memory_size):
    restored = _assert_idempotent(memory_size)
    assert restored.is_initialized
    assert restored.mode == Mode.AT_FEEDING
    assert restored.current_heading_steps == [0, 16384, 32768, 49152]
    if field_present(memory_size, "pos_x16") or field_present(memory_size, "pos_xf"):
        assert restored.position == (10.0, -20.0)
    if field_present(memory_size, "salt"):
        assert restored.salt == 9
    else:
        assert restored.salt == 0
    if field_present(memory_size, "eat_life"):
        assert restored.lifetime_eat_days == 40
        assert restored.summer_feed_days == 12
    else:
        # The 7-bit counter stores "mature plus this summer".
        assert restored.summer_feed_days == 12
        assert restored.lifetime_eat_days == 42
    pred_fine = field_present(memory_size, "pred_x16") and field_present(
        memory_size, "pred_y16"
    )
    if pred_fine or field_present(memory_size, "pred_yf"):
        assert restored.zones[ZoneIndex.PREDATOR].center == (5.0, 6.0)
    if field_present(memory_size, "plan0"):
        assert restored.plan_days_per_depth == [25, 0, 10, 1]
        assert restored.current_day_in_plan == 3


@pytest.mark.parametrize("memory_size", list(range(1, 33)))
def test_prefix_round_trip_ignores_fields_that_do_not_fit(memory_size):
    state = _populated_state()
    state.cruise_feed = 1
    state.cruise_breed = 2
    state.brake = 3
    state.patience = 4
    raw = bytearray(memory_size)
    write_memory(raw, state)
    restored = read_memory(raw)
    again = bytearray(memory_size)
    write_memory(again, restored)
    assert again == raw
    assert restored.cruise_feed == 1
    if field_present(memory_size, "patience"):
        assert restored.patience == 4
    else:
        assert restored.patience == 0
    if not field_present(memory_size, "feed_x"):
        assert not restored.feeding_entry_point_known
    smaller = bytearray(raw)
    if memory_size > 1:
        nested = read_memory(smaller, memory_size=memory_size - 1)
        assert nested.cruise_feed == restored.cruise_feed
        assert minimum_bytes("cruise_feed") == 1
