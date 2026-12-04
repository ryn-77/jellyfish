"""Score Chart, Route, and Sweep on the tiny-memory grid.

Usage (from the repository root):
    uv run python players/group3/tiny_bakeoff.py
    uv run python players/group3/tiny_bakeoff.py --policies chart --memories 8 --seeds 1

The grid from the plan is seeds 1..10, J=10, S=3 years, T=3600 days, at
1, 2, 4, and 8 bytes. A deep-only player is the baseline. Results land in
players/group3/results/tiny_<timestamp>.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

# `python players/group3/tiny_bakeoff.py` puts this directory on sys.path, not
# the repository root. The simulator imports need the root.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
import csv
import os
import random
import statistics
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

from core.action import Action
from core.depth import Depth
from core.engine import Engine, Group, SimConfig
from core.ocean import Ocean
from core.player import Player
from core.runner import spawn_points
from core.stats import GroupStats
from players.group3.player import Player3

RESULTS = Path(__file__).resolve().parent / "results"
POLICIES = ("chart", "route", "sweep", "deep")


class DeepPlayer(Player):
    """The old fallback: ride the slowest current and never choose."""

    def act(self, snapshot) -> Action:
        return Action(Depth.DEEP)


def _run_one(job: tuple) -> dict:
    policy, memory, seed, tweak = job
    os.environ["GROUP3_TINY"] = policy
    os.environ["GROUP3_TINY_TWEAK"] = "1" if tweak else "0"
    try:
        rng = random.Random(seed)
        ocean = Ocean.generate(rng)
        starts = spawn_points(rng, ocean, 10)
        config = SimConfig(
            memory_size=memory,
            lifetime_days=3 * 360,
            initial_jellyfish=10,
            days=3600,
            max_population=2000,
        )
        if policy == "deep":
            player: Player = DeepPlayer(
                memory, config.lifetime_days, random.Random(seed)
            )
        else:
            player = Player3(
                memory,
                config.lifetime_days,
                random.Random(seed),
                tiny_policy=policy,
                tiny_tweak=tweak,
            )
        group = Group(
            0,
            "3",
            "Group 3",
            player,
            random.Random(seed),
            GroupStats(initial=10),
        )
        engine = Engine(ocean, [group], config, starts)
        engine.run()
        stats = group.stats.to_dict()
        stats.update(
            {
                "policy": policy,
                "tweak": tweak,
                "memory_bytes": memory,
                "seed": seed,
                "error": group.error,
            }
        )
        return stats
    except Exception:  # noqa: BLE001 - one bad job must not hide the rest
        return {
            "policy": policy,
            "tweak": tweak,
            "memory_bytes": memory,
            "seed": seed,
            "error": traceback.format_exc(),
            "final_population": 0,
            "births": 0,
            "deaths_predator": 0,
            "extinct_day": 0,
            "day_reached_10J": None,
        }


def _alive(row: dict) -> bool:
    return (
        row["error"] is None
        and row["extinct_day"] is None
        and row["final_population"] > 0
    )


def _median(values: list[float]) -> float:
    return statistics.median(values) if values else 0.0


def _key(rows: list[dict]) -> tuple:
    survived = _median([1.0 if _alive(row) else 0.0 for row in rows])
    births = _median([row["births"] or 0 for row in rows])
    eaten = _median([row["deaths_predator"] or 0 for row in rows])
    reached = [row["day_reached_10J"] for row in rows if row["day_reached_10J"]]
    day10 = statistics.median(reached) if reached else 1e9
    return (survived, births, -eaten, -day10)


def _works_well(memory: int, rows: list[dict]) -> bool:
    alive = sum(_alive(row) for row in rows)
    births = _median([row["births"] or 0 for row in rows])
    reached = [row for row in rows if row["day_reached_10J"]]
    if memory >= 8:
        return alive >= 7 and births >= 10 and len(reached) >= 5
    if memory >= 4:
        return alive >= 5 and births >= 10
    if memory >= 2:
        return alive >= 3 and births > 0
    return sum((row["births"] or 0) > 0 for row in rows) >= 3


def _worth_shipping(rows: list[dict], baseline: list[dict]) -> bool:
    if any(row["error"] is not None for row in rows):
        return False
    alive = sum(_alive(row) for row in rows)
    births = _median([row["births"] or 0 for row in rows])
    return _key(rows) > _key(baseline) and (alive >= 3 or births >= 1)


def summarize(rows: list[dict]) -> None:
    print(f"rows {len(rows)}  crashes {sum(row['error'] is not None for row in rows)}")
    for memory in sorted({row["memory_bytes"] for row in rows}):
        print(f"\n{memory} bytes")
        groups: dict[tuple, list[dict]] = {}
        for row in rows:
            if row["memory_bytes"] != memory:
                continue
            groups.setdefault((row["policy"], row["tweak"]), []).append(row)
        baseline = groups.get(("deep", False), [])
        for (policy, tweak), sample in groups.items():
            alive = sum(_alive(row) for row in sample)
            births = _median([row["births"] or 0 for row in sample])
            eaten = _median([row["deaths_predator"] or 0 for row in sample])
            reached = [
                row["day_reached_10J"] for row in sample if row["day_reached_10J"]
            ]
            day10 = "-" if not reached else str(int(statistics.median(reached)))
            label = policy + ("+tweak" if tweak else "")
            extra = ""
            if policy != "deep" and baseline:
                extra = " ship" if _worth_shipping(sample, baseline) else " below"
                if _works_well(memory, sample):
                    extra += " good"
            print(
                f"  {label:<16} alive {alive}/{len(sample)}  births {births}  "
                f"eaten {eaten}  10J {day10}{extra}"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--policies", nargs="+", default=["chart", "route", "sweep", "deep"]
    )
    parser.add_argument("--memories", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(1, 11)))
    parser.add_argument("--tweak", action="store_true")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    args = parser.parse_args()
    jobs = [
        (policy, memory, seed, args.tweak)
        for policy in args.policies
        for memory in args.memories
        for seed in args.seeds
    ]
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_run_one, job) for job in jobs]
        for done in as_completed(futures):
            row = done.result()
            rows.append(row)
            print(
                f"{row['policy']} M{row['memory_bytes']} seed {row['seed']} "
                f"tweak {row['tweak']} births {row['births']} "
                f"final {row['final_population']} extinct {row['extinct_day']} "
                f"10J {row['day_reached_10J']}",
                flush=True,
            )
    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = RESULTS / f"tiny_{stamp}.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(path)
    summarize(rows)


if __name__ == "__main__":
    main()
