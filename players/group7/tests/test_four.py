from players.group7.four import Four


def test_food_round_trip_and_unknown():
    mem = bytearray(4)
    assert Four.food(mem) is None
    Four.set_food(mem, (-20, 37))
    assert Four.food(mem) == (-20, 37)
    Four.set_food(mem, (0, 0))  # (0, 0) is reserved for "unknown"
    assert Four.food(mem) is not None


def test_fields_do_not_overlap():
    mem = bytearray(4)
    for depth, heading in enumerate((0.0, 90.0, 180.0, 270.0)):
        Four.set_heading(mem, depth, heading)
    Four.set_food(mem, (-64, 63))
    Four.set_home_current(mem, 2)
    assert Four.headings(mem) == (0, 4, 8, 12)
    assert Four.food(mem) == (-64, 63)
    assert Four.home_current(mem) == 2


def test_home_byte_round_trip():
    mem = bytearray(5)
    assert Four.home(mem) is None
    Four.set_home(mem, (-3, 7))
    assert Four.home(mem) == (-3, 7)
    assert Four.home(bytearray(4)) is None  # no home byte at 4 B
