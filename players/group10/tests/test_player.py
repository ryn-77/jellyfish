"""Tests for Group 10's birth timing and its low-memory strategies.

Run with: uv run python -m pytest players/group10/tests
"""

import random

import pytest

from core.depth import Depth
from core.parse_args import parse_args
from core.runner import build_engine
from core.seasons import Season
from core.snapshot import JellyfishSnapshot
from players.group10.player import Player10

SEASONS = (Season.SPRING, Season.SUMMER, Season.FALL, Season.WINTER)


def snapshot(
    day,
    year=2,
    born=(280, 1),
    capacity=0,
    depth=Depth.DEEP,
    heading=0.0,
    memory=None,
    feeding=False,
    breeding=False,
    predator=False,
):
    """What a jellyfish senses on `day` of `year`; `born` is (day, year)."""
    return JellyfishSnapshot(
        day_of_year=day,
        year=year,
        season=SEASONS[(day - 1) // 90],
        birth_day_of_year=born[0],
        birth_year=born[1],
        depth=depth,
        heading=heading,
        speed=depth.speed,
        velocity=(0.0, -depth.speed),
        in_feeding_zone=feeding,
        in_breeding_zone=breeding,
        in_predator_zone=predator,
        reproduction_capacity=capacity,
        memory=bytearray(1) if memory is None else memory,
    )


def player(memory_size=1, lifetime_days=360):
    return Player10(memory_size, lifetime_days, random.Random(0))


# ------------------------------------------------------------- birth timing
def test_one_year_lifetime_holds_births_at_the_start_of_winter():
    # Born on day 330, so it dies on day 330: plenty of time left on day 271.
    assert player()._hold_births(snapshot(271, born=(330, 1), capacity=6))


def test_births_start_on_the_latest_start_day():
    p = player()
    late = snapshot(p.BIRTH_LATEST_START, born=(350, 1), capacity=6)
    assert p._hold_births(snapshot(late.day_of_year - 1, born=(350, 1), capacity=6))
    assert not p._hold_births(late)


def test_births_start_early_enough_to_finish_before_the_parent_dies():
    # Born on day 300: its last day is 299. Six births and two spare days
    # mean it must start on day 292.
    p = player()
    assert p._hold_births(snapshot(291, born=(300, 1), capacity=6))
    assert not p._hold_births(snapshot(292, born=(300, 1), capacity=6))


@pytest.mark.parametrize("lifetime_days", [540, 720, 5400])
def test_longer_lifetimes_never_hold_births(lifetime_days):
    p = player(lifetime_days=lifetime_days)
    assert not p._hold_births(snapshot(271, capacity=6))


def test_holding_births_only_changes_the_reproduce_flag():
    held = player().act(snapshot(271, born=(330, 1), capacity=6, breeding=True))
    free = player(lifetime_days=540).act(snapshot(271, capacity=6, breeding=True))
    assert (held.depth, held.eat, held.reproduce) == (free.depth, free.eat, False)
    assert free.reproduce


# ------------------------------------------------------------ 1-3 bytes
# Byte 0: bits 0-1 counter-current, 2-3 how squarely it opposes deep,
# bit 4 cruising lineage, bits 6-7 entry-push days left.
CRUISING, ARMED = 1 << 4, 3 << 6


def survey(headings, seed=0):
    """Run an original through its five survey days. Returns its memory."""
    p = Player10(1, 5400, random.Random(seed))
    memory, depth = bytearray(1), Depth.SURFACE
    for age in range(5):
        s = snapshot(
            1 + age,
            year=1,
            born=(1, 1),
            depth=depth,
            heading=headings[depth],
            memory=memory,
        )
        depth = p.act(s).depth
    return memory


OPPOSED = {Depth.SURFACE: 90, Depth.SHALLOW: 0, Depth.MEDIUM: 180, Depth.DEEP: 0}
ONE_WAY = {Depth.SURFACE: 90, Depth.SHALLOW: 45, Depth.MEDIUM: 300, Depth.DEEP: 0}


def test_survey_keeps_the_current_that_opposes_deep():
    # Deep flows north and medium south: two deep days undo one medium day.
    memory = survey(OPPOSED)
    counter, quality = memory[0] & 3, (memory[0] >> 2) & 3
    assert (counter, quality) == (Depth.MEDIUM, 3)
    assert Player10._DEEP_DAYS[counter][quality] == 2


def test_survey_finds_nothing_when_no_current_opposes_deep():
    memory = survey(ONE_WAY)
    counter, quality = memory[0] & 3, (memory[0] >> 2) & 3
    assert Player10._DEEP_DAYS[counter][quality] == 0  # it lingers on deep alone


def test_survey_splits_lineages_between_resting_and_cruising():
    cruising = [bool(survey(OPPOSED, seed)[0] & CRUISING) for seed in range(40)]
    assert 10 <= sum(cruising) <= 30


def test_micro_hovers_on_deep_and_the_counter_current():
    p = player(lifetime_days=5400)
    memory = bytearray([Depth.MEDIUM | (3 << 2)])  # settled in the zone
    depths = [
        p.act(snapshot(day, feeding=True, memory=memory)).depth
        for day in range(100, 109)
    ]
    assert depths.count(Depth.MEDIUM) == 3
    assert depths.count(Depth.DEEP) == 6


def test_micro_races_when_the_zone_is_about_to_open():
    p = player(lifetime_days=5400)
    for lineage in (0, CRUISING):
        memory = bytearray([3 | lineage | ARMED])  # no counter-current
        s = snapshot(91 - p.SEARCH_LEAD_DAYS, memory=memory)
        assert p.act(s).depth == Depth.SURFACE


def test_micro_off_season_rests_or_cruises_by_lineage():
    p = player(lifetime_days=5400)
    resting, cruising = bytearray([3 | ARMED]), bytearray([3 | CRUISING | ARMED])
    rested = {p.act(snapshot(day, memory=resting)).depth for day in range(1, 60)}
    cruised = {p.act(snapshot(day, memory=cruising)).depth for day in range(1, 60)}
    assert rested == {Depth.DEEP}
    assert cruised == {Depth.SURFACE, Depth.SHALLOW}
    assert resting[0] & CRUISING == 0 and cruising[0] & CRUISING  # it is for good


# ------------------------------------------------------- whole simulations
SHELTERED = "maps/group3/sheltered.json"


def run(*args):
    engine = build_engine(parse_args(["--players", "10", "--seed", "1", *args]))
    engine.run()
    return engine.groups[0].stats


def test_one_year_lifetime_keeps_growing():
    # Before births were timed this population peaked at 12x and died out.
    stats = run("-S", "1", "-M", "64", "-T", str(3 * 360))
    assert stats.history[-1] >= 50 * stats.initial


def test_one_byte_population_grows_where_it_can_hover():
    stats = run(
        "-M",
        "1",
        "-J",
        "40",
        "-T",
        "720",
        "--map_path",
        "maps/group2/one_byte_nursery.json",
    )
    assert stats.milestones[10] is not None


def test_one_byte_population_finds_a_zone_off_the_resting_drift():
    # On this map the surface current runs due east through both zones and
    # the deep current drifts south, off that line. A population that only
    # rests off season never feeds here; the cruising lineages do.
    stats = run("-M", "1", "-J", "40", "-T", "1080", "--map_path", SHELTERED)
    assert stats.history[-1] > 5 * stats.initial


def test_population_grows_when_every_current_points_one_way():
    stats = run(
        "-M",
        "64",
        "-J",
        "40",
        "-T",
        "720",
        "--map_path",
        "maps/group5/opposed_currents.json",
    )
    assert stats.history[-1] > 2 * stats.initial
