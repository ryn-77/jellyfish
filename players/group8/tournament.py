"""Score each shared-ocean trajectory at both the two- and five-year horizons."""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from time import perf_counter

from core.args import Args, MapArgs
from core.constants import DAYS_PER_YEAR
from core.runner import build_engine

DEFAULT_OUTPUT = Path("tournament-results/group8-tournament.jsonl")
REPO_ROOT = Path(__file__).resolve().parents[2]
SEED = 4444
TEAMS = [str(i) for i in range(1, 11)]
MAPS = (
    None,
    "maps/template/classic.json",
    "maps/template/top_right.json",
    "maps/template/wraparound.json",
    "players/group8/maps/feeding_centre.json",
    "players/group8/maps/route_calculation.json",
    "maps/group2/one_sided_currents.json",
    "maps/group3/sheltered.json",
    "maps/group5/heavy_overlap.json",
    "maps/group5/opposed_currents.json",
)
YEARS = (2, 5)
MEMORY_SIZES = (1, 2, 3, 4, 5, 8, 16)
INITIAL_POPULATIONS = (10, 40)
LIFETIMES = (1, 1.5, 2)
CUTOFF = 1_000


def run(job):
    map_path, memory, initial, lifetime = job
    start = perf_counter()
    layout = MapArgs.read(REPO_ROOT / map_path) if map_path else None
    engine = build_engine(
        Args(
            gui=False,
            seed=SEED,
            players=TEAMS,
            memory=memory,
            lifetime_years=lifetime,
            initial_jellyfish=initial,
            days=YEARS[-1] * DAYS_PER_YEAR,
            max_population=CUTOFF,
            map=layout,
            json_only=True,
        )
    )
    capped = {}
    results = []
    for years in YEARS:
        horizon = years * DAYS_PER_YEAR
        while engine.t < horizon and not engine.finished:
            engine.step()
            for group in engine.groups:
                if group.population == CUTOFF:
                    # Freeze this group’s score while the other groups keep playing.
                    capped[group.key] = engine.t, group.stats.to_dict()
                    group.alive.clear()
        scores = []
        for group in engine.groups:
            stop, stats = capped.get(group.key, (engine.t, group.stats.to_dict()))
            if group.key not in capped and stats["extinct_day"] is not None:
                stop = stats["extinct_day"]
            survived = stats["final_population"] > 0
            if group.error or (group.key in capped and stop < horizon):
                survived = None
            scores.append(
                {
                    "group": group.key,
                    "stop_day": stop,
                    "cutoff": group.key in capped,
                    "survived_horizon": survived,
                    "error": group.error,
                    **stats,
                }
            )
        # Each group ranks one place below the number of teams ahead of it.
        for score in scores:
            score["rank"] = 1 + sum(
                other["final_population"] > score["final_population"]
                for other in scores
            )
        results.append(
            {
                "map": map_path or "random",
                "seed": SEED,
                "memory": memory,
                "initial": initial,
                "lifetime": lifetime,
                "years": years,
                "scores": scores,
            }
        )
    return results, perf_counter() - start


def key(row):
    return (
        None if row["map"] == "random" else row["map"],
        row["memory"],
        row["initial"],
        row["lifetime"],
    )


def completed_jobs(output: Path) -> set[tuple]:
    horizons = {}
    if output.exists():
        with output.open() as saved:
            for line in saved:
                row = json.loads(line)
                horizons.setdefault(key(row), set()).add(row["years"])
    return {job for job, years in horizons.items() if years == set(YEARS)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    jobs = list(product(MAPS, MEMORY_SIZES, INITIAL_POPULATIONS, LIFETIMES))
    random.Random(SEED).shuffle(jobs)
    done = completed_jobs(args.output).intersection(jobs)
    pending = [job for job in jobs if job not in done]
    start = perf_counter()
    print(f"{len(pending)} trajectories pending, {len(done)} completed", flush=True)
    if not pending:
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a") as out, ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run, job) for job in pending]
        for i, future in enumerate(as_completed(futures), 1):
            rows, elapsed = future.result()
            for row in rows:
                row["trajectory_seconds"] = round(elapsed, 3)
            out.write("".join(json.dumps(row) + "\n" for row in rows))
            out.flush()
            if i % 25 == 0 or i == len(pending):
                print(
                    f"{i + len(done)}/{len(jobs)} trajectories in "
                    f"{perf_counter() - start:.1f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
