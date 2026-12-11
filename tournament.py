"""Tournament runner: all groups over the full parameter grid.

    uv run tournament.py plan                      # count runs, nothing executed
    uv run tournament.py run --workers 32          # run (resumable)
    uv run tournament.py run --shard 0/4           # this machine runs 1/4 of the grid
    uv run tournament.py summary                   # leaderboards + CSV

Design notes
- A run is one ocean + one setting of (M, J, S). All groups play it in the
  same ocean, from the same start spots, like `main.py --players 1 ... 10`.
  Groups never interact and every random stream is keyed by the group, so the
  runner simulates each group of a run as its own job: the results are the
  same as simulating them together, but a slow group no longer holds up the
  others, and the longest job is one group instead of ten.
- Players never learn T, so a 15-year run passes through exactly the same
  states as a 2-, 5- or 10-year run. We therefore simulate only the longest
  time and record results at every checkpoint in TIMES_YEARS (4x less work).
- Every ocean (random seed or map under maps/) is played RUNS_PER_OCEAN times.
  The ocean stays fixed; each repeat gets its own run seed, which changes the
  start spots, predation and the players' self.rng.
- A group stops (is frozen) once its population reaches CUTOFF: it counts as
  alive with CUTOFF jellyfish at every later checkpoint. The other groups play
  on. A group whose act() uses more than GROUP_TIME_LIMIT_S is stopped too.
- Results are appended to results/tournament/results.jsonl one line per run,
  so a crashed or preempted machine resumes where it stopped.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import pathlib
import random
import statistics
import sys
import time
import traceback
from collections import defaultdict
from multiprocessing import Pool

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "results" / "tournament"
RESULTS = OUT / "results.jsonl"

# ------------------------------------------------------------------- grid
# From the whiteboard. Edit here to change the tournament.
GROUPS = [str(i) for i in range(1, 11)]
MEMORY = [1, 2, 3, 4, 5, 8, 16, 32, 64, 256, 1024]
INITIAL_J = [10]  # whiteboard: 10, 40, 100
TIMES_YEARS = [2, 5, 10, 15]  # checkpoints of a single run
LIFETIME_YEARS = [2]  # whiteboard: 1, 1.5, 2, 15
RANDOM_SEEDS = [1, 2, 3, 4, 5]  # "random seed" oceans: zones + currents from seed
RUNS_PER_OCEAN = 1  # repeats per ocean; each changes start spots, predation, rng
# --full: everything on the whiteboard (jobs already done above are reused)
FULL_INITIAL_J = [10, 40, 100]
FULL_LIFETIME_YEARS = [1, 1.5, 2, 15]
CUTOFF = 10_000  # a group stops once its population reaches this
GROUP_TIME_LIMIT_S = 3 * 3600  # act() time per group per run before it is stopped

DAYS_PER_YEAR = 360


def named_maps() -> list[str]:
    return sorted(
        p.relative_to(ROOT).as_posix() for p in (ROOT / "maps").rglob("*.json")
    )


def grid() -> list[dict]:
    oceans = [{"map": None, "seed": s} for s in RANDOM_SEEDS] + [
        {"map": m, "seed": 0} for m in named_maps()
    ]
    runs = []
    for ocean, run, m, j, s, g in itertools.product(
        oceans, range(RUNS_PER_OCEAN), MEMORY, INITIAL_J, LIFETIME_YEARS, GROUPS
    ):
        spec = {**ocean, "run": run, "memory": m, "J": j, "S": s, "groups": [g]}
        spec["key"] = run_key(spec)
        runs.append(spec)
    # Deterministic shuffle: spreads slow configurations across workers/shards.
    random.Random(0).shuffle(runs)
    return runs


def run_key(spec: dict) -> str:
    ocean = spec["map"] or f"seed{spec['seed']}"
    key = f"{ocean}|run{spec['run']}|M{spec['memory']}|J{spec['J']}|S{spec['S']}"
    return key + "|g" + ",".join(spec["groups"])


# -------------------------------------------------------------------- run
def _worker_init(log_dir: str) -> None:
    # Player crash tracebacks go to a per-worker log instead of the console.
    sys.stderr = open(  # noqa: SIM115
        pathlib.Path(log_dir) / f"worker-{os.getpid()}.log", "a", buffering=1
    )


def build(spec: dict, days: int, crashed: dict):
    """Like core.runner.build_engine, but the ocean comes from the ocean seed
    and everything else from a per-run seed. Groups whose constructor raises
    go into `crashed` instead of the engine."""
    from core.args import PLAYERS, MapArgs
    from core.engine import Engine, Group, SimConfig
    from core.ocean import Ocean
    from core.runner import spawn_points
    from core.stats import GroupStats

    m = MapArgs.read(ROOT / spec["map"]) if spec["map"] else None
    ocean = Ocean.generate(
        random.Random(spec["seed"]),
        feeding=m.feeding if m else None,
        breeding=m.breeding if m else None,
        predator=m.predator if m else None,
        headings=m.headings if m else None,
    )
    # Same for every memory size and lifetime: only the ocean, the repeat and
    # J change the start spots.
    run_seed = f"{spec['map'] or spec['seed']}:run{spec['run']}"
    start = spawn_points(random.Random(f"{run_seed}:spawn"), ocean, spec["J"])
    config = SimConfig(
        memory_size=spec["memory"],
        lifetime_days=max(1, round(spec["S"] * DAYS_PER_YEAR)),
        initial_jellyfish=spec["J"],
        days=days,
        max_population=2 * CUTOFF,  # never binds: groups stop at CUTOFF
    )
    groups = []
    for key in spec.get("groups", GROUPS):
        # seeds use the group key, not its slot, so results don't depend on
        # which other groups are playing
        try:
            player = PLAYERS[key](
                config.memory_size,
                config.lifetime_days,
                random.Random(f"{run_seed}:player:{key}"),
            )
        except Exception as e:  # noqa: BLE001 (player constructor raised)
            crashed[key] = f"{type(e).__name__}: {e}"
            continue
        groups.append(
            Group(
                index=GROUPS.index(key),
                key=key,
                name=f"Group {key}",
                player=player,
                rng=random.Random(f"{run_seed}:world:{key}"),
                stats=GroupStats(initial=spec["J"]),
            )
        )
    return Engine(ocean, groups, config, start)


def run_one(spec: dict) -> dict:
    t0 = time.perf_counter()
    days = max(TIMES_YEARS) * DAYS_PER_YEAR
    checkpoints = {y * DAYS_PER_YEAR: y for y in TIMES_YEARS}
    crashed: dict[str, str] = {}
    eng = build(spec, days, crashed)
    everyone = list(eng.groups)
    cps: dict[str, dict] = {g.key: {} for g in everyone}
    status = {g.key: "ok" for g in everyone}
    cutoff_day: dict[str, int] = {}

    while eng.t < days and eng.groups:
        eng.step()
        y = checkpoints.get(eng.t)
        for g in list(eng.groups):
            if y is not None:
                cps[g.key][str(y)] = _snap(g, eng.t)
            # Removing a group from the engine stops simulating it.
            if g.error is not None:
                status[g.key] = "crash"
            elif g.population >= CUTOFF:
                cutoff_day[g.key] = eng.t
            elif g.time_used > GROUP_TIME_LIMIT_S:
                status[g.key] = "timeout"
            elif g.population > 0:
                continue
            eng.groups.remove(g)

    groups = {}
    for g in everyone:
        st = status[g.key]
        # Fill checkpoints after an early stop. Extinct/crashed -> 0, cutoff ->
        # CUTOFF (counts as survived), timeout -> unknown (None).
        for y in TIMES_YEARS:
            if str(y) in cps[g.key]:
                continue
            if st == "timeout":
                cps[g.key][str(y)] = None
            else:
                final = CUTOFF if g.key in cutoff_day else 0
                cps[g.key][str(y)] = _snap(g, y * DAYS_PER_YEAR, final=final)
        groups[g.key] = {
            "status": st,
            "error": g.error,
            "checkpoints": cps[g.key],
            "cutoff_day": cutoff_day.get(g.key),
            "births": g.stats.births,
            "deaths_predator": g.stats.deaths_predator,
            "deaths_age": g.stats.deaths_age,
            "act_time_s": round(g.time_used, 2),
        }
    for key, err in crashed.items():
        groups[key] = {
            "status": "crash",
            "error": err,
            "checkpoints": {str(y): _cp(0, None, None, None) for y in TIMES_YEARS},
        }
    return {
        **spec,
        "status": "ok",
        "groups": dict(sorted(groups.items(), key=lambda kv: int(kv[0]))),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _snap(g, day: int, final: int | None = None) -> dict:
    """Results as they would be for a run of `day` days."""
    pop = min(g.population if final is None else final, CUTOFF)
    ms = g.stats.milestones

    def by(d):
        return d if d is not None and d <= day else None

    return _cp(pop, by(ms[10]), by(ms[100]), by(g.stats.extinct_day))


def _cp(pop, d10, d100, extinct) -> dict:
    return {
        "final": pop,
        "survived": pop > 0,
        "day_10J": d10,
        "day_100J": d100,
        "extinct_day": extinct,
    }


def done_keys() -> set[str]:
    if not RESULTS.exists():
        return set()
    keys = set()
    with RESULTS.open() as f:
        for line in f:
            try:
                keys.add(json.loads(line)["key"])
            except (json.JSONDecodeError, KeyError):
                pass  # a line cut off by a preempted machine
    return keys


def cmd_plan(ns) -> None:
    runs = _select(grid(), ns.shard)
    done = done_keys()
    print(
        f"oceans: {len(RANDOM_SEEDS)} random seeds + {len(named_maps())} maps, "
        f"{RUNS_PER_OCEAN} runs each"
    )
    print(
        f"grid: memory {MEMORY}\n      J {INITIAL_J}\n      S {LIFETIME_YEARS}"
        f"\n      T {TIMES_YEARS} years (checkpoints of one run)"
        f"\n      groups {GROUPS}"
    )
    print(
        f"jobs (one group each): {len(runs)} ({len(runs) - len(done & {r['key'] for r in runs})} left)"
    )


def _select(runs: list[dict], shard: str | None) -> list[dict]:
    if not shard:
        return runs
    k, n = map(int, shard.split("/"))
    return [r for i, r in enumerate(runs) if i % n == k]


def cmd_run(ns) -> None:
    runs = _select(grid(), ns.shard)
    if ns.limit:
        runs = runs[: ns.limit]
    done = done_keys()
    todo = [r for r in runs if r["key"] not in done]
    print(f"{len(todo)} jobs to do ({len(runs) - len(todo)} already done)", flush=True)
    if not todo:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    log_dir = OUT / "logs"
    log_dir.mkdir(exist_ok=True)
    # A preempted machine can leave a half-written last line: end it so the
    # next result starts on a fresh line (the broken run is simply redone).
    if RESULTS.exists() and RESULTS.stat().st_size:
        with RESULTS.open("rb") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                with RESULTS.open("a") as g:
                    g.write("\n")

    t0 = time.time()
    with (
        RESULTS.open("a") as f,
        Pool(ns.workers, _worker_init, (str(log_dir),), maxtasksperchild=20) as pool,
    ):
        for i, res in enumerate(pool.imap_unordered(_safe_run, todo, chunksize=1), 1):
            f.write(json.dumps(res) + "\n")
            f.flush()
            if i % ns.progress == 0 or i == len(todo):
                el = time.time() - t0
                eta = el / i * (len(todo) - i)
                print(
                    f"{i}/{len(todo)}  elapsed {el / 3600:.2f} h  "
                    f"eta {eta / 3600:.2f} h  last: {res['key']} "
                    f"{res['status']} {res.get('wall_s', 0):.0f}s",
                    flush=True,
                )


def _safe_run(spec: dict) -> dict:
    try:
        return run_one(spec)
    except Exception:  # noqa: BLE001 (runner bug: record it, keep going)
        return {**spec, "status": "runner_error", "error": traceback.format_exc()}


# ---------------------------------------------------------------- summary
def load() -> list[dict]:
    """Every *.jsonl in the results folder (e.g. one per cloud shard)."""
    rows: dict[str, dict] = {}
    for path in sorted(OUT.glob("*.jsonl")):
        with path.open() as f:
            for line in f:
                try:
                    r = json.loads(line)
                    rows[r["key"]] = r
                except (json.JSONDecodeError, KeyError):
                    pass
    return list(rows.values())


def flat_rows(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        for g, gr in (r.get("groups") or {}).items():
            for t, cp in gr["checkpoints"].items():
                out.append(
                    {
                        "group": g,
                        "ocean": r["map"] or f"seed{r['seed']}",
                        "run": r["run"],
                        "memory": r["memory"],
                        "J": r["J"],
                        "S": r["S"],
                        "T": int(t),
                        "status": gr["status"],
                        **(cp or {"final": None}),
                    }
                )
    return out


def cmd_summary(ns) -> None:
    rows = load()
    # While the tournament is still running, some groups have finished more
    # runs than others. Ranking them on different runs would be unfair, so by
    # default only runs that every group has finished are compared.
    run_id = lambda r: r["key"].rsplit("|g", 1)[0]
    have = defaultdict(set)
    for r in rows:
        have[run_id(r)].update((r.get("groups") or {}).keys())
    complete = {k for k, gs in have.items() if set(GROUPS) <= gs}
    if not ns.include_partial:
        rows = [r for r in rows if run_id(r) in complete]
    flat = flat_rows(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "group",
                "ocean",
                "run",
                "memory",
                "J",
                "S",
                "T",
                "status",
                "final",
                "survived",
                "day_10J",
                "day_100J",
                "extinct_day",
            ],
        )
        w.writeheader()
        # group (numerically), then map, then the settings within a map
        w.writerows(
            sorted(
                flat,
                key=lambda r: (
                    int(r["group"]),
                    r["ocean"],
                    r["run"],
                    r["memory"],
                    r["J"],
                    r["S"],
                    r["T"],
                ),
            )
        )

    total = len(grid()) // len(GROUPS)
    lines = [
        f"# Tournament summary: {len(complete)} of {total} runs complete",
        "",
        (
            "Every group is compared on the same runs: only runs that all "
            f"{len(GROUPS)} groups have finished are included."
            if not ns.include_partial
            else "Includes unfinished runs, so groups may be compared on "
            "different runs."
        ),
        "",
    ]
    status = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if r["status"] != "ok":
            status["runner"][r["status"]] += 1
        for g, gr in (r.get("groups") or {}).items():
            status[g][gr["status"]] += 1
    lines += [
        "## Status (per group per run)",
        "",
        "| group | ok | crash | timeout | other |",
        "|---|---|---|---|---|",
    ]
    for g in sorted(status, key=lambda g: int(g) if g.isdigit() else 99):
        s = status[g]
        other = sum(v for k, v in s.items() if k not in ("ok", "crash", "timeout"))
        lines.append(f"| {g} | {s['ok']} | {s['crash']} | {s['timeout']} | {other} |")

    lines += ["", "## Overall leaderboard (all configurations)", ""]
    lines += _table(flat, None)
    for dim in ("T", "memory", "J", "S"):
        lines += ["", f"## Mean final population by {dim}", ""]
        lines += _pivot(flat, dim)
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {OUT / 'results.csv'} and {OUT / 'summary.md'}")


def _table(flat, _) -> list[str]:
    by = defaultdict(list)
    for r in flat:
        if r["final"] is not None:
            by[r["group"]].append(r)
    stats = []
    for g, rs in by.items():
        n = len(rs)
        stats.append(
            (
                g,
                n,
                sum(r["survived"] for r in rs) / n,
                statistics.mean(r["final"] for r in rs),
                sum(r["day_10J"] is not None for r in rs) / n,
                sum(r["day_100J"] is not None for r in rs) / n,
                _median([r["day_10J"] for r in rs if r["day_10J"] is not None]),
                _median([r["day_100J"] for r in rs if r["day_100J"] is not None]),
            )
        )
    stats.sort(key=lambda s: -s[3])
    out = [
        (
            "| group | results | survived | mean final | reached 10J "
            "| reached 100J | median day 10J | median day 100J |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for g, n, sv, mf, r10, r100, d10, d100 in stats:
        out.append(
            f"| {g} | {n} | {sv:.0%} | {mf:,.0f} | {r10:.0%} | {r100:.0%} "
            f"| {d10} | {d100} |"
        )
    return out


def _pivot(flat, dim) -> list[str]:
    vals = sorted({r[dim] for r in flat})
    cell = defaultdict(list)
    for r in flat:
        if r["final"] is not None:
            cell[(r["group"], r[dim])].append(r["final"])
    groups = sorted({r["group"] for r in flat}, key=int)
    out = [
        f"| group | {' | '.join(f'{dim}={v}' for v in vals)} |",
        "|---" * (len(vals) + 1) + "|",
    ]
    for g in groups:
        cells = [
            f"{statistics.mean(cell[(g, v)]):,.0f}" if cell[(g, v)] else "-"
            for v in vals
        ]
        out.append(f"| {g} | {' | '.join(cells)} |")
    return out


def _median(xs):
    return round(statistics.median(xs)) if xs else "-"


def main() -> None:
    global OUT, RESULTS, INITIAL_J, LIFETIME_YEARS
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run"):
        sp = sub.add_parser(name)
        sp.add_argument("--shard", help="k/n: run only every n-th run, starting at k")
        sp.add_argument(
            "--full",
            action="store_true",
            help="whole whiteboard grid: J 10/40/100 and lifetime 1/1.5/2/15",
        )
        if name == "run":
            sp.add_argument("--workers", type=int, default=os.cpu_count())
            sp.add_argument("--limit", type=int, help="only the first N runs (testing)")
            sp.add_argument("--progress", type=int, default=25)
    sp = sub.add_parser("summary")
    sp.add_argument(
        "--include-partial",
        action="store_true",
        help="also count runs that not every group has finished",
    )
    for sp in sub.choices.values():
        sp.add_argument("--out", default=str(OUT), help="results folder")
    ns = p.parse_args()
    OUT = pathlib.Path(ns.out).resolve()
    RESULTS = OUT / "results.jsonl"
    if getattr(ns, "full", False):
        INITIAL_J, LIFETIME_YEARS = FULL_INITIAL_J, FULL_LIFETIME_YEARS
    {"plan": cmd_plan, "run": cmd_run, "summary": cmd_summary}[ns.cmd](ns)


if __name__ == "__main__":
    main()
