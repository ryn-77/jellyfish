"""Departure-day rules for the season switch."""

import os

from players.group3.schedule import (
    ARRIVAL_MARGIN_DAYS_FEEDING,
    LAST_DAY_OF_SUMMER,
    LAST_DAY_OF_WINTER,
    SUMMER_START_DAY,
    WINTER_START_DAY,
    scheduled_departure_day,
    should_depart,
    should_leave_for_breeding,
    should_leave_for_feeding,
)


def test_ten_day_breeding_trip_departs_on_day_256():
    assert scheduled_departure_day(10, WINTER_START_DAY, 5) == 256
    assert should_depart(256, 10, WINTER_START_DAY, LAST_DAY_OF_WINTER, 5)
    assert not should_depart(255, 10, WINTER_START_DAY, LAST_DAY_OF_WINTER, 5)


def test_hundred_day_breeding_trip_departs_in_summer():
    departure = scheduled_departure_day(100, WINTER_START_DAY, 5)
    assert SUMMER_START_DAY <= departure <= LAST_DAY_OF_SUMMER
    assert should_leave_for_breeding(departure, 100, reproduction_capacity=1)


def test_two_hundred_fifty_day_trip_does_not_depart_once_capacity_exists():
    # Capacity is assigned on day 181. A 250-day trip from then misses winter.
    assert not any(
        should_leave_for_breeding(day, 250, reproduction_capacity=1)
        for day in range(181, LAST_DAY_OF_WINTER + 1)
    )


def test_zero_capacity_never_departs_for_breeding():
    assert not should_leave_for_breeding(256, 10, reproduction_capacity=0)
    assert not should_leave_for_breeding(166, 100, reproduction_capacity=0)


def test_shipped_default_includes_the_one_way_rescues():
    from players.group3.strategies import Strategies

    os.environ.pop("GROUP3_STRATEGIES", None)
    shipped = Strategies.resolve(None)
    assert shipped.label() == "season+predator+sprint+rim+park"
    assert shipped.season and shipped.predator
    assert shipped.sprint and shipped.rim and shipped.park
    assert not shipped.stagger and not shipped.linalg and not shipped.clear
    full = Strategies.resolve("full")
    assert full.label() == "full"
    assert not full.sprint and not full.rim and not full.park
    assert (
        Strategies.resolve("sprint+clear+rim+park").label() == "sprint+clear+rim+park"
    )


def test_feeding_departure_aims_at_the_start_of_summer():
    assert scheduled_departure_day(40, SUMMER_START_DAY, 5) == 46
    # Feeding leaves later than breeding: a 2-day margin puts a 40-day trip on day 49.
    assert (
        scheduled_departure_day(40, SUMMER_START_DAY, ARRIVAL_MARGIN_DAYS_FEEDING) == 49
    )
    assert should_leave_for_feeding(49, 40)
    assert not should_leave_for_feeding(48, 40)
    # Still in winter: the window is next spring, so we hold.
    assert not should_leave_for_feeding(300, 40)
