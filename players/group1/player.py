"""Group 1 jellyfish player dispatching cleanly by memory budget.

Active strategies (selected automatically from `self.memory_size`):
    1-7 bytes (M < 8):  Counter-current hover + Markov lawnmower sweep (Strat1B)
    8-15 bytes: Two-zone LP waypoint shuttle (Strat8B)
    16+ bytes: Coverage search and precise waypoint navigation (Strat16B)

Decommissioned strategies (kept for reference, not dispatched):
    2 bytes (Strat2B): 4-heading exact hover + perpendicular sweep
    4 bytes (Strat4B): 4-heading + home (x, y) LP navigator
"""

from __future__ import annotations

import random

from core.action import Action
from core.constants import DAYS_PER_YEAR
from core.player import Player
from core.seasons import Season
from core.snapshot import JellyfishSnapshot
from players.group1.strat_1B import Strat1B
from players.group1.strat_8B import Strat8B
from players.group1.strat_16B import Strat16B

# Decommissioned intermediate strategies (Strat1B + Strat8B alone finishes #1 overall):
# from players.group1.strat_2B import Strat2B
# from players.group1.strat_4B import Strat4B


class Player1(Player):
    """Group 1 jellyfish policy selecting its strategy from `self.memory_size`."""

    def __init__(
        self, memory_size: int, lifetime_days: int, rng: random.Random
    ) -> None:
        super().__init__(memory_size, lifetime_days, rng)
        if memory_size >= 16:
            self._strat: Player = Strat16B(memory_size, lifetime_days, rng)
        elif memory_size >= 8:
            self._strat = Strat8B(memory_size, lifetime_days, rng)
        # Decommissioned 4B / 2B strategies:
        # elif memory_size >= 4:
        #     self._strat = Strat4B(memory_size, lifetime_days, rng)
        # elif memory_size >= 2:
        #     self._strat = Strat2B(memory_size, lifetime_days, rng)
        else:
            self._strat = Strat1B(memory_size, lifetime_days, rng)

    def act(self, snapshot: JellyfishSnapshot) -> Action:
        action = self._strat.act(snapshot)
        if (
            self.lifetime_days != DAYS_PER_YEAR
            or snapshot.season != Season.WINTER
            or not snapshot.reproduction_capacity
            or not snapshot.in_breeding_zone
            or snapshot.in_predator_zone
        ):
            return action

        days_left = min(
            DAYS_PER_YEAR + 1 - snapshot.day_of_year,
            self.lifetime_days - snapshot.age_days,
        )
        if days_left <= snapshot.reproduction_capacity + 2:
            return action
        return Action(action.depth, eat=action.eat, reproduce=False)
