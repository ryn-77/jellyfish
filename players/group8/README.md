# Group 8 player

Summer in the feeding zone, spawn in winter, travel in between.

| File            | Job                                                      |
| :-------------- | :------------------------------------------------------- |
| `player.py`     | Yearly cycle, exploration, dead reckoning                |
| `navigation.py` | Routes over current pairs, predator detours, zone dwell  |
| `zones.py`      | Zone-centre estimates, recalibrated on every observation |
| `memory.py`     | Bit-packed state; layout chosen from the memory size     |
| `genes.py`      | Heritable settings that mutate in offspring              |
| `homing.py`     | 3-5 bytes: offset from the feeding zone, plus currents   |
| `tiny.py`       | 1-2 bytes: inherited zone holding and routes, no map     |
| `evaluate.py`   | Multi-seed comparison                                    |

## Memory tiers (bits per field)

| Bytes | Position (each axis) | Heading (each) | Feeding (each axis) | Predator (each axis) | Genes |
| :---- | -------------------: | -------------: | ------------------: | -------------------: | ----: |
| 6     |                    7 |              3 |                   5 |                    3 |     0 |
| 7     |                    8 |              4 |                   6 |                    3 |     0 |
| 8-9   |                    9 |              5 |                   6 |                    4 |     1 |
| 10-15 |                   11 |              6 |                   7 |                    6 |     3 |
| 16+   |                   16 |              8 |                   8 |                    8 |     6 |

Positions are relative to the estimated breeding-zone centre, so it needs no
storage. From 22 bytes, headings and zone centres use 16 bits, and `extras.py`
adds new kinds of memory as they fit (edge crossings from 49 bytes and trip
times from 77; the visited map and best spot are switched off).

```bash
uv run python -m pytest players/group8/tests
uv run python -m players.group8.evaluate --memory 1 6 8 16 1024 --seeds 20
```

## Tournament

Run from the repository root:

```bash
uv run python -m players.group8.tournament --workers 10 --output tournament-results/group8-tournament.jsonl
```

The runner uses seed 4444 and puts Groups 1–10 in each ocean. It crosses ten
maps, memory sizes of 1, 2, 3, 4, 5, 8, and 16 bytes, starting populations of
10 and 40 per group, and individual lifetimes of 1, 1.5, and 2 years. Each
of the 420 trajectories is scored at years 2 and 5.

Each JSONL row records all ten groups for one scenario and horizon. Groups
stop independently at 1,000 jellyfish. A group that reaches the cutoff before
the horizon has unknown survival at that horizon. Ranks use final population
with shared places for ties (1, 2, 2, 4). Rerunning with the same output path
skips trajectories that already have scores for both horizons.
