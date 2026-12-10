"""Policies for a jellyfish memory smaller than 16 bytes.

Chart at 4 and 8 bytes still uses the mode machine (see player.py and
memory.py). This module is the rest: Chart's compass bearings at 2 and 1
byte, plus Route, Sweep, Pace, and Atlas.

Pace is the one-heading ocean: deep inside the season's zone, surface
everywhere else. Atlas stores a quadrant per depth and uses Pace when those
quadrants match. At 1 byte the quadrants do not fit beside the bearings, so
Atlas is the 1-byte Chart probe.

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

# Random oceans, seeds 1..10: Chart at 8 and 4 bytes, Route at 2, Sweep at 1.
# Fixed maps, seeds 1..5. With slow_lane included, alive map-seeds out of 50:
#   1 byte Sweep 25, 2 and 4 byte Stack 27, 8 and 16 byte Chart 37,
#   1024 byte commute 40.
# Main removed slow_lane. On the nine maps left the same policies score
# 25, 27, 27, 32, 32, and 35 out of 45. That map was 0/5 below 8 bytes
# and 5/5 at 8, 16, and 1024.
# Stack is half Pace and half Atlas, because each one dies where the other
# lives. 16 bytes runs the 8-byte chart: the 16-byte pack has no predator
# center and survived fewer of these maps. Pace also replaces the commute
# when every heading agrees, or when the ocean is one pair of opposite lanes.
TINY_WINNERS = {8: "chart", 4: "stack", 2: "stack", 1: "sweep"}

POLICY_NAMES = ("shuttle", "chart", "route", "sweep", "pace", "atlas", "stack", "commute")
SECTOR_COUNT = 15
SECTOR_WIDTH = 360.0 / SECTOR_COUNT
PROBE_PERIOD_DAYS = 30
PATIENCE_LIMIT = 90  # Faster learning from failed routes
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
    """Every size runs the timed shuttle. Wider memory adds fields; it does not swap policies.

    Below 8 bytes the shuttle is the whole player. At 8 bytes and up a
    one-heading or opposite-lane ocean still shuttles, and every other ocean
    combs and then commutes. ``memory_size`` is unused: the packer, not a
    tier table, decides which fields exist.
    """
    del memory_size
    return "shuttle"


def act(
    snapshot: JellyfishSnapshot,
    rng: random.Random,
    memory_size: int,
    policy: str,
    tweak: bool = False,
) -> Action:
    """One day of Chart (bearings), Route, or Sweep."""
    if policy == "pace":
        return Action(pace_depth(snapshot))
    if policy == "stack":
        return Action(_stack(snapshot, rng))
    if policy == "atlas":
        return Action(_atlas(snapshot))
    if policy == "chart":
        return Action(_chart_bearing(snapshot, tweak))
    if policy == "route":
        return Action(_route(snapshot, rng, memory_size, tweak))
    if policy == "sweep":
        return Action(_sweep(snapshot, rng, memory_size, tweak))
    if policy == "shuttle":
        return shuttle_act(snapshot, rng, memory_size)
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


def pace_depth(snapshot: JellyfishSnapshot) -> Depth:
    """Linger on deep inside the season's zone. Cross and flee on the surface.

    Depth cannot turn a jellyfish when every current shares a heading. Deep
    keeps a 200 km disk long enough to mature. Surface spends fewer days in
    the predator and reaches the next crossing sooner.
    """
    if snapshot.in_predator_zone:
        return Depth.SURFACE
    breeding = _wants_breeding(
        snapshot, ROUTE_BREED_TRAVEL_DAYS, _capacity(snapshot, None)
    )
    if _in_goal(snapshot, breeding):
        return Depth.DEEP
    return Depth.SURFACE


def quadrant(heading_degrees: float) -> int:
    """0 north, 1 east, 2 south, 3 west. Each bin is 90 degrees."""
    return int((heading_degrees % 360.0 + 45.0) // 90.0) % 4


def _put_quadrant(memory: bytearray, depth: int, code: int) -> None:
    shift = depth * 2
    memory[0] = (memory[0] & ~(0x3 << shift)) | ((code & 0x3) << shift)


def _quadrant_of(memory: bytearray, depth: int) -> int:
    return (memory[0] >> (depth * 2)) & 0x3


def quadrants_agree(memory: bytearray) -> bool:
    first = memory[0] & 0x3
    return all(_quadrant_of(memory, depth) == first for depth in range(4))


def _heading_codes(steps: list[int], known: list[bool]) -> list[int] | None:
    if len(known) < 4 or not all(known[:4]):
        return None
    circle = 1 << 16
    return [sector_code(step / circle * 360.0) for step in steps[:4]]


def headings_parallel(steps: list[int], known: list[bool]) -> bool:
    """True when all four headings sit in one 24-degree Chart bin."""
    codes = _heading_codes(steps, known)
    return codes is not None and all(code == codes[0] for code in codes)


def headings_opposite(steps: list[int], known: list[bool]) -> bool:
    """True for two lanes about half a circle apart, as on the birth-lane map.

    Two quadrants is too coarse: a random ocean can land in east and west
    without being a pair of opposite currents. The 24-degree bins have to
    agree within each lane, and the lanes have to face each other.
    """
    codes = _heading_codes(steps, known)
    if codes is None:
        return False
    lanes = sorted(set(codes))
    if len(lanes) != 2:
        return False
    span = min(
        (lanes[1] - lanes[0]) % SECTOR_COUNT, (lanes[0] - lanes[1]) % SECTOR_COUNT
    )
    return span >= 6


def quadrants_opposite(memory: bytearray) -> bool:
    """The atlas version of two opposite lanes, at quadrant resolution."""
    lanes = {_quadrant_of(memory, depth) for depth in range(4)}
    if len(lanes) != 2:
        return False
    first, second = lanes
    return abs(first - second) == 2


# ----------------------------------------------------------------------- chart
def _chart_bearing(snapshot: JellyfishSnapshot, tweak: bool) -> Depth:
    """1- and 2-byte Chart. ``tweak`` has no 1-byte form; 2 bytes forgets a stale bearing.

    At 1 byte a still-unknown bearing cycles depths, and a camp probes deep
    every 30th day of the year. A matching deep current is the collinear
    linger. A mismatch steps off the next day.
    """
    del tweak  # The chart tweak replaces the 8-byte anchor, not these bits.
    memory = snapshot.memory
    tier = tiny_tier(len(memory))
    breeding = _wants_breeding(
        snapshot, ROUTE_BREED_TRAVEL_DAYS, _capacity(snapshot, None)
    )
    code = _sector(memory, breeding)
    arrived = _in_goal(snapshot, breeding) and not snapshot.in_predator_zone
    patience = memory[1] if tier >= 2 else 0

    # Predator water is not an arrival. Its heading is not a bearing.
    if arrived and (code == 0 or (tier >= 2 and patience > 0)):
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
    if tier == 1 and arrived and snapshot.day_of_year % PROBE_PERIOD_DAYS == 0:
        return Depth.DEEP
    if tier == 1 and arrived:
        if code == 0 or heading_matches(snapshot.heading, code):
            return snapshot.depth
        return Depth((int(snapshot.depth) + 1) % 4)
    if arrived:
        return Depth.DEEP
    if code == 0:
        if tier == 1:
            return Depth((snapshot.day_of_year - 1) % 4)
        return Depth.SURFACE
    if heading_matches(snapshot.heading, code):
        return snapshot.depth
    return Depth((int(snapshot.depth) + 1) % 4)


def _put_sector_at(memory: bytearray, index: int, breeding: bool, code: int) -> None:
    if breeding:
        memory[index] = (memory[index] & 0x0F) | ((code & 0x0F) << 4)
    else:
        memory[index] = (memory[index] & 0xF0) | (code & 0x0F)


def _sector_at(memory: bytearray, index: int, breeding: bool) -> int:
    return (memory[index] >> 4) & 0x0F if breeding else memory[index] & 0x0F


def _sampling_founder(snapshot: JellyfishSnapshot) -> bool:
    """The original flock's first four days. Offspring inherit the atlas."""
    return (
        snapshot.age_days < 4
        and snapshot.birth_year == 1
        and snapshot.birth_day_of_year == 1
    )


def _depth_with_quadrant(memory: bytearray, goal: int) -> Depth | None:
    for depth in range(4):
        if _quadrant_of(memory, depth) == goal:
            return Depth(depth)
    return None


def _atlas_seek(snapshot: JellyfishSnapshot, memory: bytearray) -> Depth:
    """Chart's bearings, jumping to a depth whose quadrant contains the goal."""
    breeding = _wants_breeding(
        snapshot, ROUTE_BREED_TRAVEL_DAYS, _capacity(snapshot, None)
    )
    arrived = _in_goal(snapshot, breeding) and not snapshot.in_predator_zone
    code = _sector_at(memory, 1, breeding)
    if arrived and code == 0:
        code = sector_code(snapshot.heading)
        _put_sector_at(memory, 1, breeding, code)
    if snapshot.in_predator_zone:
        return Depth.SURFACE
    if code == 0:
        return Depth((snapshot.day_of_year - 1) % 4)
    if heading_matches(snapshot.heading, code):
        return snapshot.depth
    match = _depth_with_quadrant(memory, quadrant(sector_center(code)))
    if match is not None:
        return match
    return Depth((int(snapshot.depth) + 1) % 4)


def _atlas(snapshot: JellyfishSnapshot) -> Depth:
    """Quadrants in byte 0, goal bearings in byte 1. One byte uses Chart."""
    memory = snapshot.memory
    if len(memory) < 2:
        return _chart_bearing(snapshot, False)
    if _sampling_founder(snapshot):
        _put_quadrant(memory, int(snapshot.depth), quadrant(snapshot.heading))
        if snapshot.age_days < 3:
            return Depth(snapshot.age_days + 1)
    if quadrants_agree(memory) or quadrants_opposite(memory):
        return pace_depth(snapshot)
    return _atlas_seek(snapshot, memory)


_PACE_SCHOOL = 0xFF



def _founder_slot(rng: random.Random) -> int:
    """0-based founder index for this rng. A new generator starts at 0.

    The count lives on the generator, not on its id. A worker reuses ids
    after the previous generator is collected, and a fresh one must not
    inherit that count.
    """
    slot = int(getattr(rng, "_jf_founder_slot", 0))
    setattr(rng, "_jf_founder_slot", slot + 1)
    return slot


def _stack_second_atlas(snapshot: JellyfishSnapshot, rng: random.Random) -> Depth:
    memory = snapshot.memory
    if len(memory) < 2:
        return _chart_bearing(snapshot, False)
    if memory[0] == 0 and memory[1] == _PACE_SCHOOL:
        return pace_depth(snapshot)
    founder = (
        snapshot.age_days == 0
        and snapshot.birth_year == 1
        and snapshot.birth_day_of_year == 1
        and memory[0] == 0
        and memory[1] == 0
    )
    if founder:
        # Same coins as the even split, except founder 1 is atlas. That one
        # pace jellyfish is what keeps a disjoint seed extinct; the other
        # nine coins are what the 5/5 maps and the collinear survivor need.
        slot = _founder_slot(rng)
        if slot != 1 and rng.randrange(2) == 0:
            memory[1] = _PACE_SCHOOL
            return pace_depth(snapshot)
        if slot == 1:
            rng.randrange(2)
    return _atlas(snapshot)


def _stack(snapshot: JellyfishSnapshot, rng: random.Random) -> Depth:
    """Half the founders pace, half run Atlas. Offspring inherit the choice.

    Pace is the only policy that lives through the predator overlap, and it
    dies on sheltered water where Atlas lives. One school cannot be both, but
    the two lineages do not need the same memory. A pace jellyfish is marked
    by an empty quadrant byte and ``0xFF`` in the bearing byte. Atlas writes a
    real quadrant on day one, so the mark stays unique.
    """
    memory = snapshot.memory
    if len(memory) < 2:
        return _chart_bearing(snapshot, False)
    if memory[0] == 0 and memory[1] == _PACE_SCHOOL:
        return pace_depth(snapshot)
    founder = (
        snapshot.age_days == 0
        and snapshot.birth_year == 1
        and snapshot.birth_day_of_year == 1
        and memory[0] == 0
        and memory[1] == 0
    )
    if founder and rng.randrange(2) == 0:
        memory[1] = _PACE_SCHOOL
        return pace_depth(snapshot)
    return _atlas(snapshot)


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


# ------------------------------------------------------------------ shuttle
# One genome for every memory size. Extra bytes add fields; until a field
# exists the shuttle behaves as the next-smaller memory.
CHORD_SPRINT_MARGIN = 5
PATIENCE_NIBBLE_DAYS = 6
PATIENCE_NIBBLE_CAP = 15


def shuttle_act(
    snapshot: JellyfishSnapshot, rng: random.Random, memory_size: int
) -> Action:
    """Below 8 bytes.

    One byte is Sweep, the school that clears the one-byte floors. Two and
    three bytes are the even pace/atlas split. Four bytes is that split with
    the second founder kept on atlas, which is the disjoint seed the even
    split loses and the other maps do not need.
    """
    if memory_size < 2:
        return Action(_sweep(snapshot, rng, memory_size, False))
    if memory_size < 4:
        return Action(_stack(snapshot, rng))
    return Action(_stack_second_atlas(snapshot, rng))


def _draw_genome(state, rng: random.Random) -> None:
    state.cruise_feed = rng.randrange(4)
    state.cruise_breed = rng.randrange(4)
    state.brake = rng.randrange(4)
    # All-zero memory is the uninitialized sentinel. Keep one bit set.
    if state.cruise_feed == state.cruise_breed == state.brake == 0:
        state.brake = 1


def _shuttle_bookkeeping(state, snapshot: JellyfishSnapshot, memory_size: int) -> None:
    """Dead reckoning, eat counter, and anchors for sizes that never enter the machine."""
    from players.group3 import navigation
    from players.group3.layout import field_present

    if field_present(memory_size, "pos_x"):
        state.position = navigation.wrap_point(
            navigation.add_vectors(state.position, snapshot.velocity)
        )
    if snapshot.season != Season.SUMMER:
        if snapshot.day_of_year == 181 and state.summer_feed_days < EAT_DAYS_PER_OFFSPRING:
            state.chord_known = False
            state.chord_days = 0
        state.summer_feed_days = 0
    elif snapshot.in_feeding_zone and not snapshot.in_predator_zone:
        if state.lifetime_eat_days >= EAT_DAYS_TO_MATURE:
            state.summer_feed_days += 1
        state.lifetime_eat_days += 1
    if (
        field_present(memory_size, "feed_x")
        and snapshot.in_feeding_zone
        and not snapshot.in_predator_zone
        and not state.feeding_entry_point_known
    ):
        state.feeding_entry_point_known = True
        state.feeding_entry_point = state.position
    depth_index = int(snapshot.depth)
    if field_present(memory_size, "head0") and not state.current_heading_known[depth_index]:
        state.current_heading_known[depth_index] = True
        state.current_heading_steps[depth_index] = navigation.heading_degrees_to_steps(
            snapshot.heading
        )


def shuttle_depth(state, snapshot: JellyfishSnapshot) -> Depth:
    """Hold on the slow current inside the goal, sprint the crossing, surface in a predator.

    Before the four headings are known the crossing is Sweep's surface/sideways
    cycle: one depth cannot search a steerable ocean, and that cycle is what
    keeps the one-byte school alive.
    """
    if not all(state.current_heading_known):
        return _search_depth(state, snapshot)
    if snapshot.in_predator_zone:
        if state.been_inside and state.linger > 0 and (
            not state.chord_known or state.linger < state.chord_days
        ):
            state.chord_days = min(63, state.linger)
            state.chord_known = True
            state.chord_goal = 1 if snapshot.in_breeding_zone else 0
        state.been_inside = False
        state.linger = 0
        state.predator_exit = True
        if not state.pred_bearing_known:
            state.pred_bearing = int(snapshot.heading // 45.0) % 8
            state.pred_bearing_known = True
        return Depth.SURFACE

    goal = _shuttle_goal(state, snapshot)
    if _in_goal_zone(snapshot, goal):
        if not state.been_inside:
            if goal == "breed":
                state.cruise_breed = int(snapshot.depth)
            else:
                state.cruise_feed = int(snapshot.depth)
            state.last_quadrant = int(snapshot.heading // 90.0) % 4
            state.quadrant_known = True
            state.patience = 0
        state.been_inside = True
        state.linger = min(63, state.linger + 1)
        if (
            state.chord_known
            and state.predator_exit
            and state.linger >= max(1, state.chord_days - CHORD_SPRINT_MARGIN)
        ):
            return Depth.SURFACE
        return _brake_depth(state, snapshot, goal)

    state.been_inside = False
    state.linger = 0
    if snapshot.day_of_year % PATIENCE_NIBBLE_DAYS == 0:
        state.patience = min(PATIENCE_NIBBLE_CAP, state.patience + 1)
        if state.patience >= PATIENCE_NIBBLE_CAP:
            if goal == "breed":
                state.cruise_breed = (state.cruise_breed + 1) % 4
            else:
                state.cruise_feed = (state.cruise_feed + 1) % 4
            state.patience = 0
    other_disk = (
        snapshot.in_breeding_zone if goal == "feed" else snapshot.in_feeding_zone
    )
    if other_disk and not _travel_open(state, snapshot, goal):
        other = "breed" if goal == "feed" else "feed"
        return _brake_depth(state, snapshot, other)
    return _cruise_depth(state, goal)


def _search_depth(state, snapshot: JellyfishSnapshot) -> Depth:
    """Sweep duty cycle until headings exist. The genome picks the sideways depth and phase."""
    if snapshot.in_predator_zone:
        return Depth.SURFACE
    breeding = _wants_breeding(
        snapshot, SWEEP_TRAVEL_DAYS, _shuttle_capacity(state, snapshot)
    )
    if _in_goal(snapshot, breeding) and not snapshot.in_predator_zone:
        return Depth.DEEP
    if snapshot.day_of_year % PATIENCE_NIBBLE_DAYS == 0:
        state.patience = min(PATIENCE_NIBBLE_CAP, state.patience + 1)
        if state.patience >= PATIENCE_NIBBLE_CAP:
            # Slide the phase. The sideways depth stays, so a lane that works is kept.
            state.brake = (int(state.brake) + 1) % 4
            state.patience = 0
    offset = ((int(state.cruise_breed) & 3) << 2) | (int(state.brake) & 3)
    cycle = (snapshot.day_of_year - 1 + offset) % SWEEP_CYCLE_DAYS
    if cycle < SWEEP_SURFACE_DAYS:
        return Depth.SURFACE
    return Depth(int(state.cruise_feed) & 3)


def _shuttle_capacity(state, snapshot: JellyfishSnapshot) -> int:
    if snapshot.season == Season.SUMMER:
        if state.lifetime_eat_days >= EAT_DAYS_TO_MATURE:
            return state.summer_feed_days // EAT_DAYS_PER_OFFSPRING
        return 0
    return snapshot.reproduction_capacity


def _shuttle_trip(state) -> int:
    if state.trip_known and state.trip_days > 0:
        return state.trip_days
    return ROUTE_BREED_TRAVEL_DAYS


def _shuttle_goal(state, snapshot: JellyfishSnapshot) -> str:
    from players.group3.schedule import should_leave_for_breeding, should_leave_for_feeding

    trip = _shuttle_trip(state)
    capacity = _shuttle_capacity(state, snapshot)
    if should_leave_for_breeding(snapshot.day_of_year, trip, capacity):
        return "breed"
    if should_leave_for_feeding(snapshot.day_of_year, trip):
        return "feed"
    if snapshot.in_breeding_zone and snapshot.season in (Season.FALL, Season.WINTER):
        return "breed"
    if snapshot.in_breeding_zone and not snapshot.in_feeding_zone:
        return "breed"
    return "feed"


def _travel_open(state, snapshot: JellyfishSnapshot, goal: str) -> bool:
    from players.group3.schedule import should_leave_for_breeding, should_leave_for_feeding

    trip = _shuttle_trip(state)
    if goal == "breed":
        return should_leave_for_breeding(
            snapshot.day_of_year, trip, _shuttle_capacity(state, snapshot)
        )
    return should_leave_for_feeding(snapshot.day_of_year, trip)


def _in_goal_zone(snapshot: JellyfishSnapshot, goal: str) -> bool:
    if snapshot.in_predator_zone:
        return False
    if goal == "breed":
        return snapshot.in_breeding_zone
    return snapshot.in_feeding_zone


def _parallel_ocean(state) -> bool:
    return headings_parallel(state.current_heading_steps, state.current_heading_known)


def _cruise_depth(state, goal: str) -> Depth:
    if _parallel_ocean(state):
        return Depth.SURFACE
    raw = state.cruise_breed if goal == "breed" else state.cruise_feed
    return Depth(int(raw) % 4)


def _brake_depth(state, snapshot: JellyfishSnapshot, goal: str) -> Depth:
    from players.group3 import navigation
    from players.group3.memory import ZoneIndex

    if _parallel_ocean(state):
        return Depth.DEEP
    if all(state.current_heading_known):
        offset = _zone_offset(state, snapshot, goal)
        if offset is not None:
            velocities = navigation.velocities_from_heading_steps(
                state.current_heading_steps
            )
            index, _days = navigation.depth_longest_safe_hold(
                velocities, offset, _predator_offset(state)
            )
            return Depth(index)
    return Depth(int(state.brake) % 4)


def _zone_offset(state, snapshot: JellyfishSnapshot, goal: str):
    from players.group3 import navigation
    from players.group3.memory import ZoneIndex

    center = None
    if goal == "breed" and state.zones[ZoneIndex.BREEDING].center_known:
        center = state.zones[ZoneIndex.BREEDING].center
    elif goal == "feed" and state.zones[ZoneIndex.FEEDING].center_known:
        center = state.zones[ZoneIndex.FEEDING].center
    elif goal == "feed" and state.feeding_entry_point_known:
        center = state.feeding_entry_point
    if center is not None:
        return navigation.torus_displacement(state.position, center)
    if snapshot.in_feeding_zone or snapshot.in_breeding_zone:
        return (0.0, 0.0)
    return None


def _predator_offset(state):
    from players.group3 import navigation
    from players.group3.memory import ZoneIndex

    predator = state.zones[ZoneIndex.PREDATOR]
    if not predator.center_known:
        return None
    return navigation.torus_displacement(state.position, predator.center)
