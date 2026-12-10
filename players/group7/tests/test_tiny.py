import random
from types import SimpleNamespace

from core.depth import Depth
from players.group7.four import Four
from players.group7.player import Player7
from players.group7.tiny import SURVEYING, Tiny, _hover_fit


def snap(day, heading=0.0, memory=None, **kw):
    base = {
        "day_of_year": day,
        "year": 1,
        "birth_year": 1,
        "birth_day_of_year": 1,
        "age_days": day - 1,
        "heading": heading,
        "memory": memory if memory is not None else bytearray(1),
        "in_predator_zone": False,
        "in_feeding_zone": False,
        "in_breeding_zone": False,
        "reproduction_capacity": 0,
    }
    base.update(kw)
    return SimpleNamespace(**base)


def test_opposite_partner_cancels_deep():
    drift, _ = _hover_fit(int(Depth.MEDIUM), 0.0, 180.0)
    assert drift < 0.5
    drift, _ = _hover_fit(int(Depth.MEDIUM), 0.0, 0.0)
    assert drift > 4.0


def test_survey_finds_opposing_current():
    t = Tiny(1, random.Random(1))
    mem = bytearray(1)
    assert t.act(snap(1, memory=mem)).depth == Depth.DEEP
    assert t.act(snap(2, heading=90.0, memory=mem)).depth == Depth.MEDIUM
    # Medium flows straight against Deep: survey settles on it.
    t.act(snap(3, heading=270.0, memory=mem))
    assert mem[0] & SURVEYING != SURVEYING
    assert (mem[0] >> 2) & 3 == int(Depth.MEDIUM)


def test_hovers_inside_zone():
    t = Tiny(1, random.Random(1))
    mem = bytearray([(0 << 6) | (3 << 4) | (int(Depth.MEDIUM) << 2)])
    depths = {
        t.act(snap(d, memory=mem, in_feeding_zone=True, year=2)).depth
        for d in range(100, 130)
    }
    assert depths == {Depth.DEEP, Depth.MEDIUM}


def test_small_memory_strategies():
    assert isinstance(Player7(3, 1080, random.Random(1)).tiny, Tiny)
    assert isinstance(Player7(4, 1080, random.Random(1)).tiny, Four)
    assert isinstance(Player7(5, 1080, random.Random(1)).tiny, Four)
    assert Player7(6, 1080, random.Random(1)).tiny is None
