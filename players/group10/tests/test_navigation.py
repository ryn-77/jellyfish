"""Tests for Group 10 route planning, predator detours, holding and search.

Run with: uv run python -m pytest players/group10/tests
"""

import random
from math import hypot

import pytest

from core.constants import ZONE_RADIUS
from core.depth import Depth
from core.parse_args import parse_args
from core.runner import build_engine
from players.group10 import navigation as nav

# Four currents spanning the plane.
SPREAD = [nav.velocity(d, h) for d, h in zip(nav.DEPTHS, (45, 135, 225, 315))]
# Every current heads roughly north: most goals need a trip around the torus.
NORTHISH = [nav.velocity(d, h) for d, h in zip(nav.DEPTHS, (344, 341, 20, 31))]


@pytest.fixture
def point_goals(monkeypatch):
    """Aim at the exact goal point, as most tests here measure arrival at it.

    In the game the goal is a zone, and `nav.AIM_SLACK_KM` lets a route stop
    short of its centre (see `test_one_way_goal_does_not_cost_a_lap`).
    """
    monkeypatch.setattr(nav, "AIM_SLACK_KM", 0.0)


def simulate(goal, vels, predator=None, tell=True, max_days=400, arrive_km=25):
    """Follow `steer` day by day from the origin.

    Returns (days taken, final distance, days started inside the predator
    zone). `predator` is a fixed point relative to the start; with
    `tell=False` exposure is counted but the planner is not told about it.
    """
    x, y, exposed = 0.0, 0.0, 0
    for day in range(max_days):
        rel = (nav._wrap(goal[0] - x), nav._wrap(goal[1] - y))
        if hypot(*rel) < arrive_km:
            return day, hypot(*rel), exposed
        pred = None
        if predator is not None:
            pred = (nav._wrap(predator[0] - x), nav._wrap(predator[1] - y))
            exposed += hypot(*pred) < ZONE_RADIUS
        depth = nav.steer(rel, vels, pred if tell else None, nav.phase(day))
        vx, vy = vels[depth]
        x, y = x + vx, y + vy
    return max_days, hypot(*rel), exposed


@pytest.mark.parametrize("vels", [SPREAD, NORTHISH], ids=["spread", "northish"])
def test_steer_reaches_random_goals(vels, point_goals):
    rng = random.Random(0)
    for _ in range(50):
        goal = (rng.uniform(-500, 500), rng.uniform(-500, 500))
        days, dist, _ = simulate(goal, vels)
        assert dist < 25, f"stuck {dist:.0f} km from {goal}"
        # Never much slower than the planner's own estimate.
        assert days <= nav.plan(goal, vels).days + 5


def test_plan_uses_torus_wrap(point_goals):
    # Straight south is unreachable with only north-going currents, unless
    # we go north around the torus.
    route = nav.plan((0.0, 100.0), NORTHISH)
    assert route is not None


def test_route_detours_around_predator(point_goals):
    # Goal due east; the predator zone sits right on the straight line.
    goal, predator = (500.0, 0.0), (250.0, 0.0)
    _, _, straight = simulate(goal, SPREAD, predator, tell=False)
    _, dist, exposed = simulate(goal, SPREAD, predator)
    assert dist < 25
    assert straight > 0 and exposed < straight / 2


def test_predator_off_route_changes_nothing(point_goals):
    goal = (500.0, 0.0)
    far = (0.0, 500.0)
    assert nav.plan(goal, SPREAD, far) == nav.plan(goal, SPREAD)


@pytest.mark.parametrize("vels", [SPREAD, NORTHISH], ids=["spread", "northish"])
def test_steer_with_predator_still_arrives(vels, point_goals):
    rng = random.Random(2)
    for _ in range(30):
        goal = (rng.uniform(-500, 500), rng.uniform(-500, 500))
        predator = (rng.uniform(-500, 500), rng.uniform(-500, 500))
        _, dist, _ = simulate(goal, vels, predator)
        assert dist < 25


def test_one_way_goal_does_not_cost_a_lap():
    # Bearing 326 degrees: just west of every NORTHISH current (341-31), so
    # hitting the point exactly takes a lap around the torus. The shallow
    # current passes within ~90 km of it, well inside the 200 km zone.
    goal = (-200.0, -300.0)
    route = nav.plan(goal, NORTHISH)
    assert route is not None and route.days < 20
    _, dist, _ = simulate(goal, NORTHISH, max_days=25, arrive_km=nav.AIM_SLACK_KM)
    assert dist < nav.AIM_SLACK_KM


def test_safe_target_moves_away_from_predator():
    goal = (100.0, 0.0)
    # Far from the predator: unchanged.
    assert nav.safe_target(goal, (100.0, 400.0)) == goal
    assert nav.safe_target(goal, None) == goal
    # 150 km from it: pushed straight away, to SAFE_HOLD_KM from its centre.
    x, y = nav.safe_target(goal, (100.0, 150.0))
    assert x == pytest.approx(100.0) and y == pytest.approx(150.0 - nav.SAFE_HOLD_KM)
    # Never more than MAX_HOLD_SHIFT_KM from the stored point.
    x, y = nav.safe_target(goal, (100.0, 50.0))
    assert hypot(x - 100.0, y) == pytest.approx(nav.MAX_HOLD_SHIFT_KM)


def test_escape_leaves_predator_zone_fastest():
    # Predator centre 50 km north-east. Backing out on medium (south-west,
    # 10 km/day) takes ~14 days; cutting across on surface (north-east,
    # 40 km/day) takes ~7, and every day inside costs the same risk.
    assert nav.escape(SPREAD, (35.0, -35.0)) == Depth.SURFACE
    # Predator centre 150 km north, so we are near its southern edge: surface
    # (north-east) runs across it (~8 days), medium backs out slowly (~9),
    # shallow (south-east, 20 km/day) is out in ~4.
    assert nav.escape(SPREAD, (0.0, -150.0)) == Depth.SHALLOW


def test_hold_stays_near_point():
    x, y, worst = 0.0, 0.0, 0.0
    for _ in range(180):
        depth = nav.hold((nav._wrap(-x), nav._wrap(-y)), SPREAD)
        vx, vy = SPREAD[depth]
        x, y = nav._wrap(x + vx), nav._wrap(y + vy)
        worst = max(worst, hypot(x, y))
    assert worst < 45  # within one surface day of the point, never drifting


def test_hold_drifts_slowest_when_it_cannot_stay():
    # With every current heading north, standing still is impossible; the
    # best a jellyfish can do is drift with the slowest current.
    assert nav.hold((0.0, 0.0), NORTHISH) == Depth.DEEP


def test_hover_stays_put_when_two_currents_cancel():
    # Surface (north-east) and medium (south-west) oppose each other: one
    # surface day undoes four medium days.
    x, y, worst = 0.0, 0.0, 0.0
    for day in range(180):
        vx, vy = SPREAD[nav.hover(day, SPREAD)]
        x, y = x + vx, y + vy
        worst = max(worst, hypot(x, y))
    assert worst < 45  # never more than about one surface day from the start


def test_hover_rides_the_slowest_current_when_nothing_cancels():
    assert {nav.hover(day, NORTHISH) for day in range(30)} == {Depth.DEEP}


def test_sweep_alternates_lap_and_side_step():
    depths = [nav.sweep(t, SPREAD) for t in range(200)]
    assert depths[0] == Depth.SURFACE
    assert set(depths) == {Depth.SURFACE, depths[25]}
    assert depths[25] != Depth.SURFACE


@pytest.mark.parametrize("seed", [1, 3, 7])
def test_population_grows_with_8_bytes(seed):
    args = ["--players", "10", "--seed", str(seed), "-T", str(4 * 360)]
    engine = build_engine(parse_args(args))
    engine.run()
    stats = engine.groups[0].stats
    assert stats.extinct_day is None
    assert stats.milestones[10] is not None  # reached 10x the starting size
