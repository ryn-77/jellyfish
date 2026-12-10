"""Player 6 entry point: route by memory size to one strategy.

Strategies, in order of memory size:
    1-3 bytes    genome mode (adaptive.py)
    4-7 bytes    vector mode (adaptive.py)
    8-15 bytes   dead reckoning (deadreck.py)
    16-31 bytes  dead reckoning + feeding chord-pair centre
    32-63 bytes  plus predator chord-pair, strong anchor, heavy route pricing
    64+ bytes    plus Bayesian elimination grids for both zone centres

Each jellyfish's memory is its only persistent state. Newborns inherit a
copy of the parent's memory.
"""

from __future__ import annotations

from core.action import Action
from core.player import Player
from core.seasons import Season
from core.snapshot import JellyfishSnapshot
from players.group6.adaptive import AdaptiveBrain, apply_evolved
from players.group6.deadreck import DeadReckoningBrain


class Player6(Player):
    """Navigate between seasonal zones while learning currents and locations."""

    # With short lifetimes, breed as late as possible (see _reproduce).
    BREED_LATE = True
    BREED_SPARE_DAYS = 5

    def __init__(self, memory_size, lifetime_days, rng) -> None:
        super().__init__(memory_size, lifetime_days, rng)
        self.adaptive = AdaptiveBrain(rng, memory_size)
        self.deadreck = DeadReckoningBrain(rng, memory_size)
        # Evolved settings for 2-7 bytes (adaptive.py).
        apply_evolved(self, self.adaptive, memory_size)

    def act(self, snapshot: JellyfishSnapshot) -> Action:
        if len(snapshot.memory) >= 8:
            depth = self.deadreck.choose_depth(snapshot)
        else:
            depth = self.adaptive.choose_depth(snapshot)
        eat = snapshot.season == Season.SUMMER and snapshot.in_feeding_zone
        return Action(depth=depth, eat=eat, reproduce=self._reproduce(snapshot))

    def _reproduce(self, snapshot: JellyfishSnapshot) -> bool:
        """Whether to have an offspring today.

        A jellyfish dies on its birthday, lifetime_days after birth. If a
        child born today would die before next winter ends, its breeding
        time next winter ends on its birthday, so a later birth gives it
        more time. In that case wait until only enough days are left to use
        up this winter's capacity (one birth a day), plus a few spare days.
        Otherwise breed straight away.
        """
        capacity = snapshot.reproduction_capacity
        if not (
            snapshot.season == Season.WINTER
            and snapshot.in_breeding_zone
            and capacity > 0
        ):
            return False
        if not self.BREED_LATE:
            return True
        day = snapshot.day_of_year
        if day + self.lifetime_days >= 721:
            return True  # a child born today lives through all of next winter
        last_day = min(360, day + self.lifetime_days - snapshot.age_days - 1)
        days_left = last_day - day + 1  # including today
        return days_left <= capacity + self.BREED_SPARE_DAYS
