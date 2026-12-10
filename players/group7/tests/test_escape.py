from players.group7.planner import current_model
from players.group7.player import escape

# Currents flowing north, east, south and west (4-bit headings).
MODEL = current_model((0, 4, 8, 12), 4)
NORTH, EAST, SOUTH, WEST = 0, 1, 2, 3


def test_backs_out_away_from_centre():
    # Centre 150 km north of us: only the south current leaves quickly.
    assert escape((500, 500), (500, 350), MODEL) == SOUTH


def test_fast_sideways_beats_slow_backwards():
    # Centre to the east: west is only 5 km/day, the 40 km/day current
    # across the zone gets out sooner even if the estimate is off.
    assert escape((500, 500), (650, 500), MODEL) == NORTH
