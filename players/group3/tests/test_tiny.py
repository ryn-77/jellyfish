"""Tiny-memory packs: Chart bearings, Route, and Sweep."""

import random

from core.depth import Depth
from core.seasons import Season
from core.snapshot import JellyfishSnapshot
from players.group3.memory import (
    JellyfishMemory,
    Mode,
    ZoneIndex,
    read_memory,
    write_memory,
)
from players.group3.player import Player3
from players.group3.tiny import (
    PATIENCE_LIMIT,
    default_policy,
    heading_matches,
    sector_code,
    tiny_tier,
)


def _snapshot(**overrides) -> JellyfishSnapshot:
    fields = {
        "day_of_year": 100,
        "year": 2,
        "season": Season.SUMMER,
        "birth_day_of_year": 1,
        "birth_year": 1,
        "depth": Depth.SURFACE,
        "heading": 90.0,
        "speed": 40.0,
        "velocity": (40.0, 0.0),
        "in_feeding_zone": False,
        "in_breeding_zone": False,
        "in_predator_zone": False,
        "reproduction_capacity": 0,
        "memory": bytearray(1),
    }
    fields.update(overrides)
    return JellyfishSnapshot(**fields)


def _act(memory_size: int, policy: str, **overrides):
    memory = overrides.pop("memory", bytearray(memory_size))
    player = Player3(memory_size, 3 * 360, random.Random(0), tiny_policy=policy)
    snapshot = _snapshot(memory=memory, **overrides)
    return player.act(snapshot), snapshot


def test_shipped_policy_follows_the_bakeoff():
    assert default_policy(15) == "chart"
    assert default_policy(8) == "chart"
    assert default_policy(5) == "chart"
    assert default_policy(4) == "chart"
    assert default_policy(3) == "route"
    assert default_policy(2) == "route"
    assert default_policy(1) == "sweep"


def test_tiers_round_down():
    assert tiny_tier(1) == 1
    assert tiny_tier(3) == 2
    assert tiny_tier(5) == 4
    assert tiny_tier(15) == 8


def test_sector_bins_are_twenty_four_degrees():
    assert sector_code(0) == 1
    assert sector_code(90) == 5
    assert sector_code(359) == 1
    assert heading_matches(90, sector_code(90))
    assert not heading_matches(90, sector_code(0))


def test_one_byte_chart_camps_in_food_and_flees_predators():
    action, snapshot = _act(1, "chart", in_feeding_zone=True, heading=90.0)
    assert action.depth == Depth.DEEP
    assert snapshot.memory[0] & 0x0F == sector_code(90)
    assert action.eat and action.reproduce

    flee, fleeing = _act(
        1,
        "chart",
        in_feeding_zone=True,
        in_predator_zone=True,
        memory=bytearray(snapshot.memory),
    )
    assert flee.depth == Depth.SURFACE
    # The sector learned on the way in is kept while sprinting back out.
    assert fleeing.memory[0] & 0x0F == sector_code(90)


def test_one_byte_chart_steps_until_the_heading_matches():
    memory = bytearray([sector_code(0)])  # feeding sector is north, breeding unknown
    action, _snapshot_after = _act(
        1, "chart", memory=memory, heading=90.0, depth=Depth.SURFACE
    )
    assert action.depth == Depth.SHALLOW


def test_two_byte_chart_forgets_a_bearing_after_patience():
    memory = bytearray([sector_code(90), PATIENCE_LIMIT - 1])
    _action, snapshot = _act(2, "chart", memory=memory, heading=180.0)
    assert snapshot.memory[0] & 0x0F == 0
    assert snapshot.memory[1] == 0


def test_route_founder_draws_a_genome_and_predator_sprints():
    _action, snapshot = _act(
        1,
        "route",
        day_of_year=1,
        year=1,
        season=Season.SPRING,
        birth_year=1,
        birth_day_of_year=1,
    )
    assert snapshot.memory[0] != 0

    genome = bytearray([0b11100100])  # food A surface, food B shallow
    even, _ = _act(1, "route", memory=bytearray(genome), day_of_year=100)
    odd, _ = _act(1, "route", memory=bytearray(genome), day_of_year=101)
    assert even.depth == Depth.SURFACE
    assert odd.depth == Depth.SHALLOW

    sprint, _ = _act(1, "route", memory=bytearray(genome), in_predator_zone=True)
    assert sprint.depth == Depth.SURFACE


def test_route_patience_mutates_and_arrival_stores_the_trip():
    memory = bytearray([0b00000100, PATIENCE_LIMIT - 1])
    _action, snapshot = _act(2, "route", memory=memory)
    assert snapshot.memory[1] == 0
    assert snapshot.memory[0] != 0b00000100

    breeding = bytearray(4)
    breeding[0] = 0xFF
    breeding[1] = 40
    _camp, arrived = _act(
        4,
        "route",
        memory=breeding,
        day_of_year=300,
        season=Season.WINTER,
        in_breeding_zone=True,
        reproduction_capacity=3,
    )
    assert _camp.depth == Depth.DEEP
    assert arrived.memory[3] == 40
    assert arrived.memory[1] == 0


def test_route_one_byte_mutation_on_a_failed_summer():
    original = 0b00000100
    _action, snapshot = _act(
        1,
        "route",
        memory=bytearray([original]),
        day_of_year=180,
        season=Season.SUMMER,
    )
    assert snapshot.memory[0] != original


def test_sweep_cycle_camps_and_sprints():
    lane = bytearray([0x01])  # sideways = shallow, offset 0, camp = deep
    early, _ = _act(1, "sweep", memory=bytearray(lane), day_of_year=1, year=2)
    sideways, _ = _act(1, "sweep", memory=bytearray(lane), day_of_year=25, year=2)
    assert early.depth == Depth.SURFACE
    assert sideways.depth == Depth.SHALLOW

    camp, _ = _act(
        1,
        "sweep",
        memory=bytearray([0x00]),
        in_feeding_zone=True,
        year=2,
    )
    assert camp.depth == Depth.DEEP

    on_sideways, _ = _act(
        1,
        "sweep",
        memory=bytearray([0x80 | 0x01]),
        in_feeding_zone=True,
        year=2,
    )
    assert on_sideways.depth == Depth.SHALLOW

    sprint, _ = _act(1, "sweep", memory=bytearray(lane), in_predator_zone=True, year=2)
    assert sprint.depth == Depth.SURFACE


def test_eight_and_four_byte_chart_round_trip():
    state = JellyfishMemory(
        is_initialized=True,
        mode=Mode.AT_FEEDING,
        position=(0.0, 0.0),
        current_heading_known=[True, True, True, True],
        current_heading_steps=[0, 16384, 32768, 49152],
        feeding_entry_point_known=True,
        feeding_entry_point=(0.0, 0.0),
        lifetime_eat_days=42,
        summer_feed_days=12,
    )
    raw = bytearray(8)
    write_memory(raw, state)
    restored = read_memory(raw)
    assert restored.is_initialized
    assert restored.mode == Mode.AT_FEEDING
    assert restored.position == (0.0, 0.0)
    assert restored.feeding_entry_point_known
    assert restored.feeding_entry_point == (0.0, 0.0)
    assert all(restored.current_heading_known)
    assert restored.lifetime_eat_days == 42
    assert restored.summer_feed_days == 12
    again = bytearray(8)
    write_memory(again, restored)
    assert again == raw

    state.zones[ZoneIndex.PREDATOR].center_known = True
    state.zones[ZoneIndex.PREDATOR].center = (0.0, 0.0)
    predator_raw = bytearray(8)
    write_memory(predator_raw, state, chart_predator=True)
    predator = read_memory(predator_raw, chart_predator=True)
    assert predator.zones[ZoneIndex.PREDATOR].center_known
    assert predator.zones[ZoneIndex.PREDATOR].center == (0.0, 0.0)
    assert not predator.feeding_entry_point_known

    coarse = bytearray(4)
    write_memory(coarse, state)
    four = read_memory(coarse)
    assert four.mode == Mode.AT_FEEDING
    assert four.position == (0.0, 0.0)
    assert all(four.current_heading_known)
    assert not four.feeding_entry_point_known


def test_offspring_rebase_moves_the_feeding_anchor():
    from players.group3.player import _ACT, _ActContext, initialize_newborn
    from players.group3.strategies import Strategies

    state = JellyfishMemory(
        is_initialized=True,
        position=(100.0, 0.0),
        feeding_entry_point_known=True,
        feeding_entry_point=(300.0, 0.0),
    )
    token = _ACT.set(_ActContext(Strategies(), 8, random.Random(0)))
    try:
        initialize_newborn(state, _snapshot())
    finally:
        _ACT.reset(token)
    assert state.position == (0.0, 0.0)
    assert state.feeding_entry_point == (200.0, 0.0)
    assert state.mode == Mode.AT_BREEDING
