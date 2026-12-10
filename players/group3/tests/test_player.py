"""Integration tests: Player3 running inside the real engine."""

import random

from core.args import MapArgs
from core.depth import Depth
from core.engine import Engine, Group, SimConfig
from core.geometry import torus_distance
from core.ocean import Ocean
from core.seasons import Season
from core.stats import GroupStats
from players.group3.memory import Mode, ZoneIndex, read_memory
from players.group3.player import Player3

MEMORY_SIZE = 1024
# Zones far apart, currents spanning the plane, predator out of the way.
FRIENDLY_MAP = MapArgs(
    feeding=(250.0, 250.0),
    breeding=(750.0, 700.0),
    predator=(250.0, 750.0),
    headings={
        Depth.SURFACE: 135,
        Depth.SHALLOW: 315,
        Depth.MEDIUM: 45,
        Depth.DEEP: 225,
    },
)


def make_engine(start_positions, days, memory_size=MEMORY_SIZE, seed=0) -> Engine:
    ocean = Ocean.generate(
        random.Random(seed),
        feeding=FRIENDLY_MAP.feeding,
        breeding=FRIENDLY_MAP.breeding,
        predator=FRIENDLY_MAP.predator,
        headings=FRIENDLY_MAP.headings,
    )
    config = SimConfig(
        memory_size=memory_size,
        lifetime_days=3 * 360,
        initial_jellyfish=len(start_positions),
        days=days,
        max_population=500,
    )
    group = Group(
        0,
        "3",
        "Group 3",
        Player3(memory_size, config.lifetime_days, random.Random(seed)),
        random.Random(seed),
        GroupStats(initial=len(start_positions)),
    )
    return Engine(ocean, [group], config, start_positions)


def test_eight_byte_chart_learns_currents_without_crashing():
    """8 bytes run Chart, not the old deep-only fallback."""
    engine = make_engine([(750.0, 700.0)], days=4, memory_size=8)
    engine.run()
    assert engine.groups[0].error is None
    state = read_memory(engine.groups[0].alive[0].memory)
    assert state.is_initialized
    assert all(state.current_heading_known)
    assert state.mode == Mode.COMB_SEARCH


def test_originals_discover_all_currents_then_comb():
    engine = make_engine([(750.0, 700.0)], days=4)
    engine.run()
    state = read_memory(engine.groups[0].alive[0].memory)
    assert all(state.current_heading_known)
    assert state.mode == Mode.COMB_SEARCH
    for depth in Depth:
        expected_steps = round(FRIENDLY_MAP.headings[depth] / 360 * 65536)
        assert state.current_heading_steps[depth] == expected_steps


def test_dead_reckoning_matches_true_position_for_all_generations():
    """Stored position + ancestor start == real position, offspring included."""
    start = (700.0, 650.0)
    engine = make_engine([start], days=2 * 360)
    while not engine.finished:
        engine.step()
        for jellyfish in engine.groups[0].alive:
            if jellyfish.birth_t == engine.t - 1 and jellyfish.generation > 0:
                continue  # born today: memory is the parent's until its first act
            state = read_memory(jellyfish.memory)
            # Memory holds the position sensed this morning (before drifting).
            believed_x = start[0] + state.position[0]
            believed_y = start[1] + state.position[1]
            error = torus_distance(
                believed_x, believed_y, jellyfish.prev_x, jellyfish.prev_y
            )
            assert error < 0.5, (engine.t, jellyfish.id, error)
    assert engine.groups[0].error is None
    assert engine.groups[0].stats.births > 0


def test_full_life_cycle_finds_zones_and_grows():
    engine = make_engine([(750.0, 700.0), (700.0, 650.0), (800.0, 760.0)], days=3 * 360)
    engine.run()
    group = engine.groups[0]
    assert group.error is None
    assert group.stats.births > 0
    assert group.population > 3

    # Offspring inherit usable zone centers from their ancestors.
    youngest = max(group.alive, key=lambda jellyfish: jellyfish.generation)
    state = read_memory(youngest.memory)
    assert youngest.generation >= 1
    assert (
        state.zones[ZoneIndex.FEEDING].center_known or state.feeding_entry_point_known
    )


class ScriptedRandom:
    """Yields a fixed sequence and counts draws. Only `randrange` is used."""

    def __init__(self, values: list[int]):
        self.values = list(values)
        self.draws = 0

    def randrange(self, _stop: int) -> int:
        self.draws += 1
        return self.values.pop(0)


def _snapshot(**overrides):
    from core.snapshot import JellyfishSnapshot

    fields = {
        "day_of_year": 200,
        "year": 2,
        "season": Season.FALL,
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
        "memory": bytearray(1024),
    }
    fields.update(overrides)
    return JellyfishSnapshot(**fields)


def test_originals_draw_one_salt_and_never_again():
    from players.group3.player import _ACT, _ActContext

    rng = ScriptedRandom([3, 9, 99])
    ocean = Ocean.generate(
        random.Random(0),
        feeding=FRIENDLY_MAP.feeding,
        breeding=FRIENDLY_MAP.breeding,
        predator=FRIENDLY_MAP.predator,
        headings=FRIENDLY_MAP.headings,
    )
    config = SimConfig(
        memory_size=1024,
        lifetime_days=3 * 360,
        initial_jellyfish=2,
        days=2,
        max_population=10,
    )
    player = Player3(1024, config.lifetime_days, rng, "stagger")
    group = Group(0, "3", "Group 3", player, random.Random(0), GroupStats(initial=2))
    engine = Engine(ocean, [group], config, [(750.0, 700.0), (700.0, 650.0)])
    engine.step()
    salts = []
    for jellyfish in group.alive:
        state = read_memory(jellyfish.memory)
        salts.append(state.salt)
    assert rng.draws == 2
    assert salts == [3, 9]
    engine.step()
    assert rng.draws == 2
    # The context from act() must not leak into the test process.
    assert _ACT.get(None) is None or not isinstance(_ACT.get(None), _ActContext)


def test_baseline_does_not_draw_a_salt():
    rng = ScriptedRandom([1, 2, 3, 4])
    engine = make_engine([(750.0, 700.0)], days=2)
    engine.groups[0].player = Player3(
        1024, engine.config.lifetime_days, rng, "baseline"
    )
    engine.run()
    # The salt byte is part of the prefix, so an original draws it once.
    assert rng.draws == 1
    assert engine.groups[0].error is None


def test_season_switch_stops_travel_when_the_zone_is_sensed():
    from players.group3.memory import JellyfishMemory, Mode
    from players.group3.player import _ACT, _ActContext, handle_travel
    from players.group3.strategies import Strategies

    state = JellyfishMemory(
        is_initialized=True,
        mode=Mode.TRAVEL_TO_BREEDING,
        plan_days_per_depth=[10, 0, 0, 0],
        current_day_in_plan=2,
    )
    snapshot = _snapshot(in_breeding_zone=True)
    token = _ACT.set(_ActContext(Strategies.resolve("season"), 1024, random.Random(0)))
    try:
        result = handle_travel(state, snapshot, ZoneIndex.BREEDING, Mode.AT_BREEDING)
    finally:
        _ACT.reset(token)
    assert result is None
    assert state.mode == Mode.AT_BREEDING


def test_baseline_travel_does_not_stop_early():
    from players.group3.memory import JellyfishMemory, Mode
    from players.group3.player import _ACT, _ActContext, handle_travel
    from players.group3.strategies import Strategies

    state = JellyfishMemory(
        is_initialized=True,
        mode=Mode.TRAVEL_TO_BREEDING,
        plan_days_per_depth=[10, 0, 0, 0],
        current_day_in_plan=2,
        current_heading_known=[True, True, True, True],
    )
    snapshot = _snapshot(in_breeding_zone=True)
    token = _ACT.set(
        _ActContext(Strategies.resolve("baseline"), 1024, random.Random(0))
    )
    try:
        result = handle_travel(state, snapshot, ZoneIndex.BREEDING, Mode.AT_BREEDING)
    finally:
        _ACT.reset(token)
    assert result is not None
    assert state.mode == Mode.TRAVEL_TO_BREEDING


def test_flee_uses_the_reversed_entry_velocity():
    from players.group3.memory import JellyfishMemory, Mode
    from players.group3.player import _ACT, _ActContext, choose_depth, flee_depth
    from players.group3.strategies import Strategies

    headings = [round(heading / 360 * 65536) for heading in (90, 270, 0, 180)]
    state = JellyfishMemory(
        is_initialized=True,
        mode=Mode.AT_BREEDING,
        plan_days_per_depth=[0, 0, 0, 25],
        plan_repeats=True,
        current_heading_known=[True, True, True, True],
        current_heading_steps=headings,
        lifetime_eat_days=40,
    )
    predator = state.zones[ZoneIndex.PREDATOR]
    predator.border_crossing_known = True
    predator.border_crossing_is_entry = True
    predator.border_crossing_velocity = (-40.0, 0.0)
    snapshot = _snapshot(
        in_predator_zone=True,
        in_breeding_zone=True,
        velocity=(-40.0, 0.0),
        heading=270,
        season=Season.WINTER,
        day_of_year=280,
        reproduction_capacity=1,
    )
    token = _ACT.set(
        _ActContext(Strategies.resolve("predator"), 1024, random.Random(0))
    )
    try:
        assert flee_depth(state, snapshot) == Depth.SURFACE
        # A comb rides through. Holding station steps out, and does not burn the plan.
        state.mode = Mode.COMB_SEARCH
        state.plan_repeats = True
        combed = choose_depth(state, snapshot)
        assert combed == Depth.DEEP
        assert state.current_day_in_plan == 1
        state.mode = Mode.AT_BREEDING
        state.current_day_in_plan = 0
        state.plan_repeats = True
        held = choose_depth(state, snapshot)
    finally:
        _ACT.reset(token)
    assert held == Depth.SURFACE
    assert state.current_day_in_plan == 0


def test_sprint_crosses_a_one_way_predator_on_the_surface():
    """Every current flows north, so the short geometric exit is impossible."""
    from players.group3.memory import JellyfishMemory, Mode
    from players.group3.player import _ACT, _ActContext, choose_depth
    from players.group3.strategies import Strategies

    headings = [round(heading / 360 * 65536) for heading in (0, 0, 0, 0)]
    state = JellyfishMemory(
        is_initialized=True,
        mode=Mode.COMB_SEARCH,
        plan_days_per_depth=[0, 0, 0, 25],
        plan_repeats=True,
        current_heading_known=[True, True, True, True],
        current_heading_steps=headings,
        position=(0.0, 150.0),
    )
    predator = state.zones[ZoneIndex.PREDATOR]
    predator.center_known = True
    predator.center = (0.0, 0.0)
    snapshot = _snapshot(in_predator_zone=True, velocity=(0.0, -40.0), heading=0)
    token = _ACT.set(
        _ActContext(Strategies.resolve("predator,sprint"), 1024, random.Random(0))
    )
    try:
        chosen = choose_depth(state, snapshot)
    finally:
        _ACT.reset(token)
    assert chosen == Depth.SURFACE
    assert state.plan_days_per_depth == [0, 0, 0, 0]
