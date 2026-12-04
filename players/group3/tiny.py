"""Policies for a jellyfish memory smaller than 16 bytes.

Chart at 4 and 8 bytes still uses the mode machine (see player.py and
memory.py). This module is the rest: Chart's compass bearings at 2 and 1
byte, plus Route and Sweep at every tiny size.

The one byte, least significant bit first:

Chart
    bits 3..0  feeding sector (0 unknown, 1..15 bins of 24 degrees)
    bits 7..4  breeding sector, same codes

Route
    bits 1..0  feeding depth A
    bits 3..2  feeding depth B
    bits 5..4  breeding depth A
    bits 7..6  breeding depth B
    Even days ride A, odd days ride B. Extra bytes, when present, are a
    patience counter, an eat counter, and the learned breeding-trip length.

Sweep
    bits 1..0  sideways depth
    bits 6..2  phase offset 0..31 (1 byte, and 4 bytes and up)
    bit 7      camp on the sideways depth instead of deep
    A 2-byte sweep keeps the offset in the second byte. 4 bytes and up keep
    an eat counter in the second byte.
"""

from __future__ import annotations

import random

from core.action import Action
from core.constants import EAT_DAYS_PER_OFFSPRING, EAT_DAYS_TO_MATURE
from core.depth import Depth
from core.seasons import Season
from core.snapshot import JellyfishSnapshot
from players.group3.schedule import should_leave_for_breeding

# Bake-off, seeds 1..10, J=10, three-year lifetime, 3600 days. The sort is
# median survival, then median births, then fewer predator deaths, then an
# earlier day to 10J. Chart won at 8 and 4 bytes, Route at 2, Sweep at 1.
# Each of those cleared the growth bar, so none of the prepared tweaks shipped.
TINY_WINNERS = {8: "chart", 4: "chart", 2: "route", 1: "sweep"}

POLICY_NAMES = ("chart", "route", "sweep")
SECTOR_COUNT = 15
SECTOR_WIDTH = 360.0 / SECTOR_COUNT
PATIENCE_LIMIT = 120
ROUTE_BREED_TRAVEL_DAYS = 60
SWEEP_TRAVEL_DAYS = 60
SWEEP_SURFACE_DAYS = 24
SWEEP_CYCLE_DAYS = 32

_MATURE_BIT = 0x80
_COUNT_MASK = 0x7F


def tiny_tier(memory_size: int) -> int:
    """Named tier a memory size rounds down to."""
    if memory_size >= 8:
        return 8
    if memory_size >= 4:
        return 4
    if memory_size >= 2:
        return 2
    return 1


def default_policy(memory_size: int) -> str:
    """Policy the player runs when nobody names one."""
    return TINY_WINNERS[tiny_tier(memory_size)]


def act(
    snapshot: JellyfishSnapshot,
    rng: random.Random,
    memory_size: int,
    policy: str,
    tweak: bool = False,
) -> Action:
    """One day of Chart (bearings), Route, or Sweep."""
    if policy == "chart":
        return Action(_chart_bearing(snapshot, tweak))
    if policy == "route":
        return Action(_route(snapshot, rng, memory_size, tweak))
    if policy == "sweep":
        return Action(_sweep(snapshot, rng, memory_size, tweak))
    raise ValueError(f"unknown tiny policy {policy!r}")


# ------------------------------------------------------------------- sectors
def sector_code(heading_degrees: float) -> int:
    """Bin of a compass heading. Codes 1..15; 0 is reserved for unknown."""
    bin_index = int((heading_degrees % 360.0 + SECTOR_WIDTH / 2.0) // SECTOR_WIDTH)
    return (bin_index % SECTOR_COUNT) + 1


def sector_center(code: int) -> float:
    return (code - 1) * SECTOR_WIDTH


def heading_matches(heading_degrees: float, code: int) -> bool:
    """True when ``heading_degrees`` lies in the 24-degree bin ``code``."""
    if code <= 0:
        return False
    delta = (heading_degrees - sector_center(code) + 180.0) % 360.0 - 180.0
    return abs(delta) <= SECTOR_WIDTH / 2.0 + 1e-6


def _put_sector(memory: bytearray, breeding: bool, code: int) -> None:
    if breeding:
        memory[0] = (memory[0] & 0x0F) | ((code & 0x0F) << 4)
    else:
        memory[0] = (memory[0] & 0xF0) | (code & 0x0F)


def _sector(memory: bytearray, breeding: bool) -> int:
    return (memory[0] >> 4) & 0x0F if breeding else memory[0] & 0x0F


# ----------------------------------------------------------------------- goal
def _capacity(snapshot: JellyfishSnapshot, tracked: int | None) -> int:
    """Offspring we can deliver. ``tracked`` is our summer count, if we have one."""
    if snapshot.season == Season.SUMMER:
        return 0 if tracked is None else tracked // EAT_DAYS_PER_OFFSPRING
    if snapshot.season in (Season.FALL, Season.WINTER):
        return snapshot.reproduction_capacity
    return 0


def _wants_breeding(
    snapshot: JellyfishSnapshot, travel_days: int, capacity: int
) -> bool:
    """True when today's job is the breeding zone."""
    if (
        snapshot.in_breeding_zone
        and not snapshot.in_predator_zone
        and snapshot.season in (Season.FALL, Season.WINTER)
        and snapshot.reproduction_capacity > 0
    ):
        return True
    return should_leave_for_breeding(snapshot.day_of_year, travel_days, capacity)


def _in_goal(snapshot: JellyfishSnapshot, breeding: bool) -> bool:
    return snapshot.in_breeding_zone if breeding else snapshot.in_feeding_zone


# ----------------------------------------------------------------------- chart
def _chart_bearing(snapshot: JellyfishSnapshot, tweak: bool) -> Depth:
    """1- and 2-byte Chart. ``tweak`` has no 1-byte form; 2 bytes forgets a stale bearing."""
    del tweak  # The chart tweak replaces the 8-byte anchor, not these bits.
    memory = snapshot.memory
    tier = tiny_tier(len(memory))
    breeding = _wants_breeding(
        snapshot, ROUTE_BREED_TRAVEL_DAYS, _capacity(snapshot, None)
    )
    code = _sector(memory, breeding)
    arrived = _in_goal(snapshot, breeding) and not snapshot.in_predator_zone
    patience = memory[1] if tier >= 2 else 0

    if _in_goal(snapshot, breeding) and (code == 0 or (tier >= 2 and patience > 0)):
        code = sector_code(snapshot.heading)
        _put_sector(memory, breeding, code)
    if tier >= 2:
        if arrived or code == 0:
            memory[1] = 0
        else:
            patience = min(255, patience + 1)
            if patience >= PATIENCE_LIMIT:
                _put_sector(memory, breeding, 0)
                code = 0
                patience = 0
            memory[1] = patience

    if snapshot.in_predator_zone:
        return Depth.SURFACE
    if arrived:
        return Depth.DEEP
    if code == 0:
        return Depth.SURFACE
    if heading_matches(snapshot.heading, code):
        return snapshot.depth
    return Depth((int(snapshot.depth) + 1) % 4)


# ----------------------------------------------------------------------- route
def _bump_depth(genome: int, shift: int) -> int:
    current = (genome >> shift) & 0x3
    updated = (current + 1) & 0x3
    return (genome & ~(0x3 << shift)) | (updated << shift)


def _pair_shift(breeding: bool, year: int) -> int:
    """Bit shift of the depth a failed season replaces. Year picks A or B."""
    base = 4 if breeding else 0
    return base + (2 if year % 2 else 0)


def _route_depth(genome: int, breeding: bool, day_of_year: int) -> Depth:
    base = 4 if breeding else 0
    shift = base + (0 if day_of_year % 2 == 0 else 2)
    return Depth((genome >> shift) & 0x3)


def _read_eat(memory: bytearray, index: int) -> tuple[bool, int]:
    raw = memory[index]
    mature = bool(raw & _MATURE_BIT)
    count = raw & _COUNT_MASK
    return mature, count


def _write_eat(memory: bytearray, index: int, mature: bool, count: int) -> None:
    memory[index] = (_MATURE_BIT if mature else 0) | (count & _COUNT_MASK)


def _track_eat(snapshot: JellyfishSnapshot, memory: bytearray, index: int) -> int:
    """Mirror the engine's maturity rule. Returns this summer's feed days."""
    mature, count = _read_eat(memory, index)
    if snapshot.season != Season.SUMMER:
        if mature:
            _write_eat(memory, index, True, 0)
        return 0
    if not snapshot.in_feeding_zone:
        return count if mature else 0
    if not mature:
        count += 1
        if count >= EAT_DAYS_TO_MATURE:
            _write_eat(memory, index, True, 0)
            return 0
        _write_eat(memory, index, False, count)
        return 0
    count = min(_COUNT_MASK, count + 1)
    _write_eat(memory, index, True, count)
    return count


def _randomize_founder(
    snapshot: JellyfishSnapshot, rng: random.Random, nbytes: int
) -> None:
    if snapshot.age_days != 0 or any(snapshot.memory[:nbytes]):
        return
    for index in range(nbytes):
        snapshot.memory[index] = rng.randrange(1, 256)


def _route(
    snapshot: JellyfishSnapshot, rng: random.Random, memory_size: int, tweak: bool
) -> Depth:
    memory = snapshot.memory
    tier = tiny_tier(memory_size)
    _randomize_founder(snapshot, rng, 1)
    summer_days = _track_eat(snapshot, memory, 2) if tier >= 4 else None
    capacity = _capacity(snapshot, summer_days)
    learned = memory[3] if tier >= 4 and memory[3] else ROUTE_BREED_TRAVEL_DAYS
    breeding = _wants_breeding(snapshot, learned, capacity)
    arrived = _in_goal(snapshot, breeding) and not snapshot.in_predator_zone

    if tier >= 2:
        patience = memory[1]
        if arrived:
            if breeding and tier >= 4 and patience > 0:
                memory[3] = min(255, patience)
            memory[1] = 0
        else:
            patience = min(255, patience + 1)
            if patience >= PATIENCE_LIMIT:
                memory[0] = _bump_depth(memory[0], _pair_shift(breeding, snapshot.year))
                patience = 0
            memory[1] = patience
    elif snapshot.day_of_year == 180 and not snapshot.in_feeding_zone:
        memory[0] = _bump_depth(memory[0], _pair_shift(False, snapshot.year))
    elif (
        snapshot.day_of_year == 360
        and snapshot.reproduction_capacity > 0
        and not snapshot.in_breeding_zone
    ):
        memory[0] = _bump_depth(memory[0], _pair_shift(True, snapshot.year))

    if snapshot.in_predator_zone:
        return Depth.SURFACE
    if arrived:
        if tweak:
            return _slower_of_pair(memory[0], breeding)
        return Depth.DEEP
    return _route_depth(memory[0], breeding, snapshot.day_of_year)


def _slower_of_pair(genome: int, breeding: bool) -> Depth:
    """Deeper of the goal's two depths. Deeper currents are slower."""
    base = 4 if breeding else 0
    first = (genome >> base) & 0x3
    second = (genome >> (base + 2)) & 0x3
    return Depth(max(first, second))


# ----------------------------------------------------------------------- sweep
def _sweep_offset(memory: bytearray, tier: int) -> int:
    if tier == 2:
        return memory[1] % SWEEP_CYCLE_DAYS
    return (memory[0] >> 2) & 0x1F


def _sweep_sideways(memory: bytearray) -> Depth:
    return Depth(memory[0] & 0x3)


def _sweep_camp(
    snapshot: JellyfishSnapshot, memory: bytearray, tier: int, tweak: bool
) -> Depth:
    """Depth to hold inside the goal zone. The tweak remembers the entry depth."""
    if tweak and tier >= 2:
        learned = _learned_camp(memory, tier)
        if learned is None and _entering_goal(snapshot, memory, tier):
            learned = snapshot.depth
            _store_camp(memory, tier, learned)
        if learned is not None:
            return learned
    if memory[0] & _MATURE_BIT:
        return _sweep_sideways(memory)
    return Depth.DEEP


def _learned_camp(memory: bytearray, tier: int) -> Depth | None:
    if tier == 2:
        if not (memory[0] & 0x10):
            return None
        return Depth((memory[0] >> 2) & 0x3)
    if len(memory) < 3 or not (memory[2] & _MATURE_BIT):
        return None
    return Depth(memory[2] & 0x3)


def _store_camp(memory: bytearray, tier: int, depth: Depth) -> None:
    if tier == 2:
        memory[0] = (memory[0] & ~0x1C) | 0x10 | ((int(depth) & 0x3) << 2)
        return
    memory[2] = _MATURE_BIT | (int(depth) & 0x3)


def _entering_goal(snapshot: JellyfishSnapshot, memory: bytearray, tier: int) -> bool:
    del memory, tier
    return (
        snapshot.in_feeding_zone or snapshot.in_breeding_zone
    ) and not snapshot.in_predator_zone


def _sweep(
    snapshot: JellyfishSnapshot, rng: random.Random, memory_size: int, tweak: bool
) -> Depth:
    memory = snapshot.memory
    tier = tiny_tier(memory_size)
    # Randomize the lane byte. At 2 bytes the offset lives in the next byte.
    if snapshot.age_days == 0 and memory[0] == 0 and (tier != 2 or memory[1] == 0):
        memory[0] = rng.randrange(1, 256)
        if tier == 2:
            memory[1] = rng.randrange(256)
    summer_days = _track_eat(snapshot, memory, 1) if tier >= 4 else None
    # Eat tracking uses byte 1, which at 4 bytes and up is the counter. The
    # 2-byte offset occupies that byte instead, so the counter starts at 4.
    capacity = _capacity(snapshot, summer_days)
    breeding = _wants_breeding(snapshot, SWEEP_TRAVEL_DAYS, capacity)
    arrived = _in_goal(snapshot, breeding) and not snapshot.in_predator_zone

    if snapshot.in_predator_zone:
        return Depth.SURFACE
    if arrived:
        return _sweep_camp(snapshot, memory, tier, tweak)
    index = (snapshot.day_of_year - 1 + _sweep_offset(memory, tier)) % SWEEP_CYCLE_DAYS
    if index < SWEEP_SURFACE_DAYS:
        return Depth.SURFACE
    return _sweep_sideways(memory)
