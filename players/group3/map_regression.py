"""Score group 3 on the fixed maps at each memory size.

Usage (from the repository root):
    uv run python players/group3/map_regression.py --candidates shipped
    uv run python players/group3/map_regression.py --memories 1 --seeds 1

Every memory size, map, and seed is one job in a single process pool, so the
six memory modes run together instead of one size after another. Workers
default to the machine's CPU count. Longer memories are queued first so a
short job can fill a worker that finishes early.

The grid is the maps under maps/group1, maps/group3, maps/group5,
maps/group7, and maps/template, plus maps/slow_lane.json. Seeds 1..5,
memory sizes 1, 2, 4, 8, 16, and 1024. J=10, lifetime 3 years, 3600 days.
A candidate is the shipped player, Pace, Atlas, or (below 4 bytes) Chart.
Results land in players/group3/results/maps_<timestamp>.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

# `python players/group3/map_regression.py` puts this directory on sys.path,
# not the repository root. The simulator imports need the root.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
import csv
import os
import random
import statistics
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

from core.args import MapArgs
from core.engine import Engine, Group, SimConfig
from core.ocean import Ocean
from core.runner import spawn_points
from core.stats import GroupStats
from players.group3.player import Player3

RESULTS = Path(__file__).resolve().parent / "results"
MAP_FOLDERS = (
    "maps/group1",
    "maps/group3",
    "maps/group5",
    "maps/group7",
    "maps/template",
)
MEMORIES = (1, 2, 4, 8, 16, 1024)
SEEDS = (1, 2, 3, 4, 5)
FIELDS = (
    "map",
    "candidate",
    "policy",
    "memory_bytes",
    "seed",
    "final_population",
    "births",
    "deaths_predator",
    "extinct_day",
    "day_reached_10J",
    "error",
)


def map_paths(include_slow_lane: bool = True) -> list[Path]:
    """Every shared layout the regression scores, in a stable order."""
    found: list[Path] = []
    for folder in MAP_FOLDERS:
        found.extend(sorted((_ROOT / folder).glob("*.json")))
    slow = _ROOT / "maps" / "slow_lane.json"
    if include_slow_lane and slow.is_file():
        found.append(slow)
    return found


def _default_workers() -> int:
    affinity = getattr(os, "sched_getaffinity", None)
    if affinity is not None:
        return len(affinity(0))
    return os.cpu_count() or 4


# Alive counts from maps_20261207_232413.csv (shipped, slow_lane excluded).
_SCREEN_TOTAL = {1: 25, 2: 27, 4: 27, 8: 32, 16: 32, 1024: 35}
_SCREEN_MAPS = {
    1: {
        "classic.json": 1,
        "classic_collinear.json": 0,
        "classic_collinear_disjoint.json": 1,
        "group7_birth_lanes.json": 5,
        "heavy_overlap.json": 4,
        "opposed_currents.json": 5,
        "sheltered.json": 5,
        "top_right.json": 4,
        "wraparound.json": 0,
    },
    2: {
        "classic.json": 1,
        "classic_collinear.json": 1,
        "classic_collinear_disjoint.json": 0,
        "group7_birth_lanes.json": 5,
        "heavy_overlap.json": 5,
        "opposed_currents.json": 5,
        "sheltered.json": 5,
        "top_right.json": 5,
        "wraparound.json": 0,
    },
    8: {
        "classic.json": 5,
        "classic_collinear.json": 0,
        "classic_collinear_disjoint.json": 0,
        "group7_birth_lanes.json": 5,
        "heavy_overlap.json": 5,
        "opposed_currents.json": 5,
        "sheltered.json": 5,
        "top_right.json": 5,
        "wraparound.json": 2,
    },
}
_SCREEN_MAPS[4] = dict(_SCREEN_MAPS[2])
_SCREEN_MAPS[16] = dict(_SCREEN_MAPS[8])
_SCREEN_MAPS[1024] = dict(_SCREEN_MAPS[8])
_SCREEN_MAPS[1024]["wraparound.json"] = 5


def candidates_for(memory: int) -> list[str]:
    """Shipped player, Pace, Atlas, and the 1-byte Chart probe.

    At 4 bytes and up, Chart is the shipped commute, so it is not a second job.
    """
    names = ["shipped", "pace", "atlas"]
    if memory < 4:
        names.append("chart")
    return names


def _run_one(job: tuple) -> dict:
    map_path, candidate, memory, seed = job[:4]
    label = Path(map_path).relative_to(_ROOT).as_posix()
    try:
        layout = MapArgs.read(Path(map_path))
        rng = random.Random(seed)
        ocean = Ocean.generate(
            rng,
            feeding=layout.feeding,
            breeding=layout.breeding,
            predator=layout.predator,
            headings=layout.headings or None,
        )
        starts = spawn_points(rng, ocean, 10)
        config = SimConfig(
            memory_size=memory,
            lifetime_days=3 * 360,
            initial_jellyfish=10,
            days=3600,
            max_population=2000,
        )
        policy = None if candidate == "shipped" else candidate
        player = Player3(
            memory, config.lifetime_days, random.Random(seed), tiny_policy=policy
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
        stop_at_cap = len(job) > 4 and bool(job[4])
        if stop_at_cap:
            cap = config.max_population
            while not engine.finished and group.population < cap:
                engine.step()
        else:
            engine.run()
        stats = group.stats.to_dict()
        return {
            "map": label,
            "candidate": candidate,
            "policy": player.tiny_policy,
            "memory_bytes": memory,
            "seed": seed,
            "final_population": stats["final_population"],
            "births": stats["births"],
            "deaths_predator": stats["deaths_predator"],
            "extinct_day": stats["extinct_day"],
            "day_reached_10J": stats["day_reached_10J"],
            "error": group.error,
        }
    except Exception:  # noqa: BLE001 - one bad job must not hide the rest
        return {
            "map": label,
            "candidate": candidate,
            "policy": candidate,
            "memory_bytes": memory,
            "seed": seed,
            "final_population": 0,
            "births": 0,
            "deaths_predator": 0,
            "extinct_day": 0,
            "day_reached_10J": None,
            "error": traceback.format_exc(),
        }


def _alive(row: dict) -> bool:
    return (
        row["error"] is None
        and row["extinct_day"] in (None, "")
        and (row["final_population"] or 0) > 0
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


def _misses(rows: list[dict]) -> int:
    return sum(not _alive(row) for row in rows)


def summarize(rows: list[dict]) -> None:
    print(f"rows {len(rows)}  crashes {sum(row['error'] is not None for row in rows)}")
    maps = sorted({row["map"] for row in rows})
    for memory in sorted({row["memory_bytes"] for row in rows}):
        print(f"\n{memory} bytes")
        groups: dict[str, list[dict]] = {}
        for row in rows:
            if row["memory_bytes"] != memory:
                continue
            groups.setdefault(row["candidate"], []).append(row)
        header = "  " + f"{'map':<42}" + "".join(f"{name:>10}" for name in groups)
        print(header)
        for name in maps:
            cells = []
            for sample in groups.values():
                here = [row for row in sample if row["map"] == name]
                alive = sum(_alive(row) for row in here)
                cells.append(f"{alive}/{len(here)}" if here else "-")
            print(f"  {name:<42}" + "".join(f"{cell:>10}" for cell in cells))
        # Fewer extinctions first, then the bake-off sort (higher key is better).
        ranked = sorted(
            groups,
            key=lambda name: (
                _misses(groups[name]),
                tuple(-part for part in _key(groups[name])),
            ),
        )
        winner = ranked[0]
        covered = _misses(groups[winner]) == 0
        print(
            f"  winner {winner} ({groups[winner][0]['policy']})"
            + (
                " covers every map and seed"
                if covered
                else f" misses {_misses(groups[winner])}"
            )
        )


def _alive_by_map(rows: list[dict], memory: int) -> dict[str, tuple[int, int]]:
    counts: dict[str, list[int]] = {}
    for row in rows:
        if row["memory_bytes"] != memory or row["candidate"] != "shipped":
            continue
        name = Path(row["map"]).name
        alive, total = counts.get(name, [0, 0])
        counts[name] = [alive + int(_alive(row)), total + 1]
    return {name: (pair[0], pair[1]) for name, pair in counts.items()}


def _alive_total(rows: list[dict], memory: int) -> int:
    return sum(alive for alive, _total in _alive_by_map(rows, memory).values())


def _previous_alive(path: Path, memory: int) -> dict[str, int]:
    counts: dict[str, int] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if int(row["memory_bytes"]) != memory or row["candidate"] != "shipped":
                continue
            if row["error"] or row["extinct_day"] or int(row["final_population"] or 0) <= 0:
                continue
            name = Path(row["map"]).name
            counts[name] = counts.get(name, 0) + 1
    return counts


def _gate(rows: list[dict], memories: list[int], previous: Path | None) -> bool:
    """True when this run clears the screenshot floors for the memories it scored."""
    present = set(memories)
    problems: list[str] = []

    def per_map(memory: int) -> dict[str, int]:
        return {name: alive for name, (alive, _total) in _alive_by_map(rows, memory).items()}

    def require_maps(memory: int, floors: dict[str, int]) -> None:
        got = per_map(memory)
        for name, floor in floors.items():
            if got.get(name, 0) < floor:
                problems.append(f"{memory}B {name} {got.get(name, 0)}/5 < {floor}/5")

    def require_monotone(larger: int, smaller: int) -> None:
        big, small = per_map(larger), per_map(smaller)
        for name, alive in small.items():
            if big.get(name, 0) < alive:
                problems.append(
                    f"{larger}B {name} {big.get(name, 0)}/5 < {smaller}B {alive}/5"
                )

    if {1, 2, 3, 4} <= present:
        require_maps(1, _SCREEN_MAPS[1])
        require_maps(2, _SCREEN_MAPS[2])
        require_monotone(3, 2)
        if _alive_total(rows, 4) <= _alive_total(rows, 2):
            problems.append(
                f"4B total {_alive_total(rows, 4)} does not beat 2B {_alive_total(rows, 2)}"
            )
    if 8 in present and 16 in present:
        if _alive_total(rows, 8) < _SCREEN_TOTAL[8]:
            problems.append(f"8B total {_alive_total(rows, 8)} < 32")
        if _alive_total(rows, 16) < _SCREEN_TOTAL[16]:
            problems.append(f"16B total {_alive_total(rows, 16)} < 32")
        require_monotone(16, 8)
        for name in ("heavy_overlap.json", "group7_birth_lanes.json"):
            for memory in (8, 16, 1024):
                if memory not in present:
                    continue
                got = per_map(memory).get(name, 0)
                if got < 5:
                    problems.append(f"{memory}B {name} {got}/5")
        if 1024 in present:
            if _alive_total(rows, 1024) < _SCREEN_TOTAL[1024]:
                problems.append(f"1024B total {_alive_total(rows, 1024)} < 35")
            require_monotone(1024, 16)
        if previous is not None:
            earlier = _previous_alive(previous, 4)
            got = per_map(8)
            for name in ("classic_collinear.json", "classic_collinear_disjoint.json"):
                if got.get(name, 0) < earlier.get(name, 0):
                    problems.append(
                        f"8B {name} {got.get(name, 0)}/5 < 4B {earlier.get(name, 0)}/5"
                    )
    if 32 in present and 8 not in present:
        if _alive_total(rows, 32) < _SCREEN_TOTAL[1024]:
            problems.append(f"32B total {_alive_total(rows, 32)} < 35")
        if previous is not None:
            earlier = _previous_alive(previous, 16)
            got = per_map(32)
            for name, alive in earlier.items():
                if got.get(name, 0) < alive:
                    problems.append(
                        f"32B {name} {got.get(name, 0)}/5 < 16B {alive}/5"
                    )
        if 64 in present:
            require_monotone(64, 32)
        if 1024 in present and 64 in present:
            require_monotone(1024, 64)
        for name in ("classic_collinear.json", "classic_collinear_disjoint.json"):
            print(f"  {name}")
            for memory in memories:
                seeds = [
                    f"s{row['seed']}={'alive' if _alive(row) else 'dead'}"
                    for row in rows
                    if row["memory_bytes"] == memory
                    and row["candidate"] == "shipped"
                    and Path(row["map"]).name == name
                ]
                print(f"    {memory}B {' '.join(seeds)}")

    for memory in memories:
        alive_rows = [
            row
            for row in rows
            if row["memory_bytes"] == memory
            and row["candidate"] == "shipped"
            and _alive(row)
            and row["day_reached_10J"]
        ]
        day = statistics.median(row["day_reached_10J"] for row in alive_rows) if alive_rows else None
        print(
            f"gate {memory}B alive {_alive_total(rows, memory)} "
            f"median day-to-100 {day}"
        )
    if problems:
        print("FAIL")
        for problem in problems:
            print(f"  {problem}")
        return False
    print("PASS")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--memories", nargs="+", type=int, default=list(MEMORIES))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--candidates", nargs="+", default=None)
    parser.add_argument("--preset", choices=("official",), default=None)
    parser.add_argument("--stop-at-cap", action="store_true")
    parser.add_argument("--baseline", default=None)
    parser.add_argument(
        "--previous",
        default=None,
        help="earlier gate CSV, for the monotone check against the size below",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=_default_workers(),
        help="process pool size (default: sched affinity)",
    )
    args = parser.parse_args()
    if args.preset == "official":
        if args.candidates is None:
            args.candidates = ["shipped"]
    paths = map_paths(include_slow_lane=args.preset != "official")
    jobs = []
    for memory in args.memories:
        names = args.candidates or candidates_for(memory)
        for candidate in names:
            for path in paths:
                for seed in args.seeds:
                    jobs.append(
                        (str(path), candidate, memory, seed, args.stop_at_cap)
                    )
    # Longest memories first. A 1024-byte commute that lives the full 3600
    # days should already be running while a 1-byte sweep finishes.
    jobs.sort(key=lambda job: (-job[2], job[0], job[1], job[3]))
    print(
        f"jobs {len(jobs)}  workers {args.workers}  "
        f"memories {sorted(set(args.memories))}",
        flush=True,
    )
    rows: list[dict] = []
    started = time.monotonic()
    done_count = 0
    deaths: dict[int, int] = {}
    shipped_jobs = sum(1 for job in jobs if job[1] == "shipped")
    per_memory = max(1, shipped_jobs // max(1, len(set(args.memories))))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        future_jobs = {pool.submit(_run_one, job): job for job in jobs}
        for done in as_completed(future_jobs):
            if done.cancelled():
                continue
            row = done.result()
            rows.append(row)
            done_count += 1
            print(
                f"[{done_count}/{len(jobs)}] {row['map']} {row['candidate']} "
                f"M{row['memory_bytes']} seed {row['seed']} "
                f"births {row['births']} final {row['final_population']} "
                f"extinct {row['extinct_day']}",
                flush=True,
            )
            memory = row["memory_bytes"]
            floor = _SCREEN_TOTAL.get(memory)
            if (
                args.baseline
                and row["candidate"] == "shipped"
                and floor is not None
                and not _alive(row)
            ):
                deaths[memory] = deaths.get(memory, 0) + 1
                if deaths[memory] > per_memory - floor:
                    print(
                        f"fail-fast {memory}B deaths {deaths[memory]} "
                        f"exceed {per_memory - floor}",
                        flush=True,
                    )
                    for pending, job in future_jobs.items():
                        if job[2] == memory and not pending.done():
                            pending.cancel()
    print(f"elapsed {time.monotonic() - started:.0f}s", flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = RESULTS / f"maps_{stamp}.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    print(path)
    summarize(rows)
    if args.baseline:
        previous = Path(args.previous) if args.previous else None
        if not _gate(rows, list(args.memories), previous):
            sys.exit(1)


if __name__ == "__main__":
    main()
