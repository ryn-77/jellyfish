"""Mini tournament: Group 2 against every other player, over many configs.

Two modes:

* default: every ``maps/**/*.json``, each run with ``--map-seeds`` seeds (the
  seed still sets the start spots, predation and anything the map leaves out)
* ``--seeds N``: N random oceans instead, seeds starting at ``--seed-start``

A config is one combination of lifespan (-S), starting jellyfish (-J),
simulation length (-Y, in years) and memory (-M). As in main.py, every listed
player shares one ocean per run, so all groups face the same oceans and start
spots.

Simulation length is free. Players never see T, so a 2-year run is exactly
the first 720 days of a 20-year run. Each (ocean, S, J, M) is therefore
simulated once for max(-Y) years, and the results are read at every length.

Each run writes players/group2/tournament_results/<date>_<time>.csv, e.g.
2026-12-07_16-38-05.csv, with one row per ocean x config x group x length.
Next to it go <date>_<time>_leaderboard.csv (the overview table) and
<date>_<time>_summary.md (our breakdown by config, head-to-head, and the
oceans where we die but someone else lives). The terminal shows only the
small overview table. If a run is interrupted, --resume continues the most
recent CSV (or the one you name) and skips the finished runs.

Run from the repo root:

    uv run python -m players.group2.tournament -M 1 5 32
    uv run python -m players.group2.tournament --seeds 30 -M 1 5 32
    uv run python -m players.group2.tournament --resume
    uv run python -m players.group2.tournament --summary-only

Big caps and 20-year runs are slow. Lower --max-pop (e.g. 300) for quick
checks. Survival is the main score, and it barely changes with the cap.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # also allow `python players/group2/tournament.py`
    sys.path.insert(0, str(ROOT))

import core.constants as c
from core.args import PLAYERS, Args, MapArgs
from core.runner import build_engine

RESULTS_DIR = Path(__file__).resolve().parent / "tournament_results"
STAMP_FORMAT = "%Y-%m-%d_%H-%M-%S"
STAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}(-\d+)?\.csv")

DEFAULT_LIFESPANS = (1.0, 1.5, 2.0, 3.0)
DEFAULT_INITIAL = (10, 20, 40)
DEFAULT_YEARS = (2.0, 4.0, 5.0, 10.0, 20.0)

FIELDS = (
    "map",
    "seed",
    "S",
    "J",
    "M",
    "years",
    "max_pop",
    "group",
    "key",
    "alive",
    "population",
    "peak",
    "mean_population",
    "extinct_day",
    "day_10J",
    "day_100J",
    "day_popMax",
    "error",
    "us_per_jelly_day",
    "run_births",
    "run_deaths_predator",
    "run_seconds",
)
RUN_KEY = ("map", "seed", "S", "J", "M")


@dataclass(frozen=True)
class Job:
    map: str  # "" for a random ocean, else a path relative to the repo root
    seed: int
    S: float
    J: int
    M: int

    def key(self) -> tuple[str, ...]:
        return (self.map, str(self.seed), fmt_num(self.S), str(self.J), str(self.M))


def fmt_num(v: float) -> str:
    return f"{v:g}"


# --------------------------------------------------------------------- runs
def run_job(
    job: Job, players: list[str], years: list[float], max_pop: int, quiet: bool
) -> list[dict]:
    """Simulate one ocean/config with every player; one row per group x length."""
    days = round(max(years) * c.DAYS_PER_YEAR)
    args = Args(
        gui=False,
        seed=job.seed,
        players=players,
        memory=job.M,
        lifetime_years=job.S,
        initial_jellyfish=job.J,
        days=days,
        max_population=max_pop,
        map=MapArgs.read(ROOT / job.map) if job.map else None,
        json_only=True,
    )
    start = time.perf_counter()
    with open(os.devnull, "w") as sink, contextlib.ExitStack() as stack:
        if quiet:  # crashing players print tracebacks; the CSV keeps the error
            stack.enter_context(contextlib.redirect_stdout(sink))
            stack.enter_context(contextlib.redirect_stderr(sink))
        engine = build_engine(args)
        engine.run()
    seconds = time.perf_counter() - start

    rows = []
    for g in engine.groups:
        hist = g.stats.history  # hist[d - 1] = population at the end of day d
        jelly_days = max(1, sum(hist))
        for y in years:
            n = round(y * c.DAYS_PER_YEAR)
            h = hist[:n]
            rows.append(
                {
                    "map": job.map,
                    "seed": job.seed,
                    "S": fmt_num(job.S),
                    "J": job.J,
                    "M": job.M,
                    "years": fmt_num(y),
                    "max_pop": max_pop,
                    "group": g.name,
                    "key": g.key,
                    "alive": int(h[-1] > 0),
                    "population": h[-1],
                    "peak": max(h),
                    "mean_population": round(sum(h) / n, 1),
                    "extinct_day": _first_day(h, lambda p: p == 0),
                    "day_10J": _first_day(h, lambda p: p >= 10 * job.J),
                    "day_100J": _first_day(h, lambda p: p >= 100 * job.J),
                    "day_popMax": _first_day(h, lambda p: p >= max_pop),
                    "error": g.error or "",
                    "us_per_jelly_day": round(g.time_used / jelly_days * 1e6, 2),
                    "run_births": g.stats.births,
                    "run_deaths_predator": g.stats.deaths_predator,
                    "run_seconds": round(seconds, 1),
                }
            )
    return rows


def _first_day(h: list[int], cond) -> int | str:
    return next((d for d, p in enumerate(h, 1) if cond(p)), "")


def make_jobs(a: argparse.Namespace) -> list[Job]:
    if a.seeds is None:
        files = sorted(Path(a.maps_dir).resolve().rglob("*.json"))
        if not files:
            raise SystemExit(f"no maps found under {a.maps_dir}")
        names = [p.relative_to(ROOT).as_posix() for p in files]
        oceans = [(m, a.seed_start + k) for m in names for k in range(a.map_seeds)]
    else:
        oceans = [("", a.seed_start + k) for k in range(a.seeds)]
    jobs = [
        Job(m, seed, S, J, M)
        for m, seed in oceans
        for M in a.memory
        for S in a.lifespans
        for J in a.initial
    ]
    # biggest runs first, so the pool doesn't end on one long straggler
    return sorted(jobs, key=lambda j: -j.S * j.J)


# ------------------------------------------------------------------ storage
def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def new_csv_path(out_dir: Path) -> Path:
    stamp = datetime.now().strftime(STAMP_FORMAT)
    path, n = out_dir / f"{stamp}.csv", 1
    while path.exists():  # two runs started in the same second
        n += 1
        path = out_dir / f"{stamp}-{n}.csv"
    return path


def find_csv(spec: str, out_dir: Path) -> Path:
    """'latest' -> newest <date>_<time>.csv in out_dir; otherwise a path."""
    if spec == "latest":
        found = sorted(p for p in out_dir.glob("*.csv") if STAMP_RE.fullmatch(p.name))
        if not found:
            raise SystemExit(f"no tournament CSVs in {out_dir}")
        return found[-1]
    path = Path(spec)
    if not path.exists() and (out_dir / path).exists():
        path = out_dir / path
    if not path.exists():
        raise SystemExit(f"{spec} not found")
    return path


def check_resume(rows: list[dict], a: argparse.Namespace, path: Path) -> None:
    """Refuse to mix runs made with different players, lengths, cap or mode."""
    if not rows:
        return
    before = {
        "players": sorted({r["key"] for r in rows}),
        "years": sorted({float(r["years"]) for r in rows}),
        "max_pop": sorted({int(r["max_pop"]) for r in rows}),
        "mode": "maps" if rows[0]["map"] else "random",
    }
    now = {
        "players": sorted(set(a.players)),
        "years": a.years,
        "max_pop": [a.max_pop],
        "mode": "maps" if a.seeds is None else "random",
    }
    if before != now:
        raise SystemExit(
            f"{path.name} was made with different settings:\n"
            f"  before: {before}\n  now:    {now}\n"
            "Rerun with the same settings, or drop --resume to start a new CSV."
        )


# -------------------------------------------------------------------- report
@dataclass
class Analysis:
    cases: dict[tuple, dict[str, dict]]  # (run key..., years) -> group -> row
    ranks: dict[tuple, dict[str, float]]  # case -> group -> rank (1 = best)
    groups: list[str]
    ours: str
    others: list[str]
    years: list[str]


def analyze(rows: list[dict], ours_key: str) -> Analysis:
    cases: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        cases[(*(r[k] for k in RUN_KEY), r["years"])][r["group"]] = r
    groups = sorted({r["group"] for r in rows}, key=_group_order)
    ours = next((g for g in groups if _key_of(rows, g) == ours_key), groups[0])

    def score(r: dict) -> tuple:
        days = round(float(r["years"]) * c.DAYS_PER_YEAR)
        return int(r["alive"]), int(r["population"]), int(r["extinct_day"] or days)

    ranks: dict[tuple, dict[str, float]] = {}
    for case, by_group in cases.items():
        scores = {g: score(r) for g, r in by_group.items()}
        # tied groups share the average of the ranks they span
        ranks[case] = {
            g: sum(1 for o in scores.values() if o > s)
            + (sum(1 for o in scores.values() if o == s) + 1) / 2
            for g, s in scores.items()
        }
    years = sorted({k[-1] for k in cases}, key=float)
    others = [g for g in groups if g != ours]
    return Analysis(cases, ranks, groups, ours, others, years)


def leaderboard(an: Analysis) -> list[dict]:
    table = []
    for g in an.groups:
        ks = [k for k in an.cases if g in an.cases[k]]
        rs = [an.cases[k][g] for k in ks]
        per_run = {tuple(r[k] for k in RUN_KEY): r for r in rs}.values()
        row = {
            "group": g,
            "runs": len(per_run),
            "survival": _frac(rs),
            **{
                f"survival_{y}y": _frac([r for r in rs if r["years"] == y])
                for y in an.years
            },
            "mean_population": _mean(int(r["population"]) for r in rs),
            "mean_rank": _mean(an.ranks[k][g] for k in ks),
            "best_or_tied": sum(
                1 for k in ks if an.ranks[k][g] == min(an.ranks[k].values())
            ),
            **_milestones([r for r in rs if r["years"] == an.years[-1]]),
            "us_per_jelly_day": _mean(float(r["us_per_jelly_day"]) for r in per_run),
            "crashed_runs": sum(1 for r in per_run if r["error"]),
        }
        table.append(row)
    return sorted(table, key=lambda r: (-r["survival"], r["mean_rank"]))


def overview(an: Analysis, lb: list[dict]) -> str:
    """The small table printed in the terminal."""
    headers = [
        "",
        "group",
        "survival",
        *(f"{y}y" for y in an.years),
        "mean pop",
        "mean rank",
        "10J day",
        "100J day",
        "popMax day",
        "us/jelly-day",
        "crashes",
    ]
    rows = [
        (
            "*" if r["group"] == an.ours else "",
            r["group"],
            f"{r['survival']:.0%}",
            *(f"{r[f'survival_{y}y']:.0%}" for y in an.years),
            f"{r['mean_population']:.0f}",
            f"{r['mean_rank']:.2f}",
            *(
                f"{_day(r[f'median_day_{m}'])} ({r[f'reached_{m}']:.0%})"
                for m, _ in MILESTONES
            ),
            f"{r['us_per_jelly_day']:.1f}",
            r["crashed_runs"],
        )
        for r in lb
    ]
    n_runs = len({k[:-1] for k in an.cases})
    place = next(i for i, r in enumerate(lb, 1) if r["group"] == an.ours)
    return (
        f"{n_runs} runs x {len(an.years)} lengths. Survival = alive at the end of "
        f"each length; the Ny columns split it by length. Rank: alive, then\n"
        f"population, then days survived (1 = best). Milestones: median day the\n"
        f"population first hit 10x / 100x the start or the cap, over the runs\n"
        f"that did within {an.years[-1]} years, and (in brackets) how many did.\n\n"
        + _text_table(headers, rows)
        + f"\n{an.ours} places #{place} of {len(lb)} (by survival, then mean rank)."
    )


def report_md(an: Analysis, lb: list[dict]) -> str:
    """Longer write-up saved as summary.md."""
    ours, others, cases = an.ours, an.others, an.cases
    out = ["# Tournament summary\n", "## Leaderboard\n"]
    out.append(
        _md_table(
            [
                "group",
                "survival",
                *(f"{y}y" for y in an.years),
                "mean pop",
                "mean rank",
                "best/tied",
                *(f"{m}: reached / median day" for m, _ in MILESTONES),
                "us/jelly-day",
                "crashed runs",
            ],
            [
                (
                    r["group"],
                    f"{r['survival']:.0%}",
                    *(f"{r[f'survival_{y}y']:.0%}" for y in an.years),
                    f"{r['mean_population']:.0f}",
                    f"{r['mean_rank']:.2f}",
                    r["best_or_tied"],
                    *(
                        f"{r[f'reached_{m}']:.0%} / {_day(r[f'median_day_{m}'])}"
                        for m, _ in MILESTONES
                    ),
                    f"{r['us_per_jelly_day']:.1f}",
                    r["crashed_runs"],
                )
                for r in lb
            ],
        )
    )

    dims = [("M", "memory"), ("S", "lifespan"), ("J", "start"), ("years", "years")]
    if any(k[0] for k in cases):
        dims.append(("map", "map"))
    for field, label in dims:
        i = (*RUN_KEY, "years").index(field)
        table = []
        for v in sorted({k[i] for k in cases}, key=_num_or_str):
            ks = [k for k in cases if k[i] == v]
            best = max(
                others,
                key=lambda g: (_surv_of(an, ks, g), -_mean(an.ranks[k][g] for k in ks)),
                default=None,
            )
            table.append(
                (
                    v,
                    f"{_surv_of(an, ks, ours):.0%}",
                    f"{best}: {_surv_of(an, ks, best):.0%}" if best else "-",
                    f"{_mean(_surv_of(an, ks, g) for g in others):.0%}",
                    f"{_mean(an.ranks[k][ours] for k in ks if ours in an.ranks[k]):.2f}",
                )
            )
        out.append(f"## {ours} by {label}\n")
        out.append(
            _md_table(
                [label, f"{ours} survival", "best other", "others' avg", "our rank"],
                table,
            )
        )

    h2h = []
    for g in others:
        won = lost = bigger = smaller = 0
        for cs in cases.values():
            if g not in cs or ours not in cs:
                continue
            a, b = cs[ours], cs[g]
            if a["alive"] == "1" and b["alive"] == "0":
                won += 1
            elif a["alive"] == "0" and b["alive"] == "1":
                lost += 1
            elif a["alive"] == "1":
                bigger += int(a["population"]) > int(b["population"])
                smaller += int(a["population"]) < int(b["population"])
        h2h.append((g, won, lost, bigger, smaller))
    out.append(f"## {ours} head to head\n")
    out.append(
        _md_table(
            [
                "vs",
                "we live, they die",
                "they live, we die",
                "both live: we're bigger",
                "both live: they're bigger",
            ],
            h2h,
        )
    )

    lost_cases: dict[tuple, list] = defaultdict(list)
    for k, cs in cases.items():
        if ours in cs and cs[ours]["alive"] == "0":
            alive = [g for g in others if g in cs and cs[g]["alive"] == "1"]
            if alive:
                lost_cases[(k[0] or "random", k[1])].append((k, alive))
    out.append(f"## Oceans where {ours} dies but someone else lives\n")
    if not lost_cases:
        out.append("None.\n")
    else:
        table = []
        worst = sorted(lost_cases.items(), key=lambda kv: -len(kv[1]))[:20]
        for (m, seed), items in worst:
            who: dict[str, int] = defaultdict(int)
            for _, gs in items:
                for g in gs:
                    who[g] += 1
            cfgs = sorted({f"S{k[2]} J{k[3]} M{k[4]} {k[5]}y" for k, _ in items})
            table.append(
                (
                    m,
                    seed,
                    len(items),
                    ", ".join(
                        f"{g} ({n})"
                        for g, n in sorted(who.items(), key=lambda t: -t[1])
                    ),
                    ", ".join(cfgs[:6]) + (" ..." if len(cfgs) > 6 else ""),
                )
            )
        out.append(
            _md_table(
                ["map", "seed", "cases", "who survived (cases)", "configs"], table
            )
        )
        out.append(
            "Replay one: `uv run main.py --players 2 --seed SEED -S S -J J -M M "
            "-T DAYS --gui` (add `--map_path MAP` for map runs).\n"
        )
    crashes = sorted(
        {
            (r["group"], r["error"])
            for cs in cases.values()
            for r in cs.values()
            if r["error"]
        }
    )
    if crashes:
        out.append("## Crashes\n")
        out.append(_md_table(["group", "error"], crashes))
    return "\n".join(out)


def report_paths(csv_path: Path) -> tuple[Path, Path]:
    stem = csv_path.with_suffix("")
    return Path(f"{stem}_leaderboard.csv"), Path(f"{stem}_summary.md")


def write_reports(rows: list[dict], ours_key: str, csv_path: Path) -> str:
    """Write the leaderboard CSV and summary next to csv_path; return the overview."""
    if not rows:
        return "No results yet."
    an = analyze(rows, ours_key)
    lb = leaderboard(an)
    lb_path, md_path = report_paths(csv_path)
    with open(lb_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lb[0]))
        w.writeheader()
        for r in lb:
            w.writerow(
                {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}
            )
    md_path.write_text(report_md(an, lb))
    return overview(an, lb)


MILESTONES = (("10J", "day_10J"), ("100J", "day_100J"), ("popMax", "day_popMax"))


def _milestones(rs: list[dict]) -> dict:
    """Share of runs reaching each milestone, and the median day it took."""
    out: dict = {}
    for name, col in MILESTONES:
        days = sorted(int(r[col]) for r in rs if r[col])
        out[f"reached_{name}"] = len(days) / len(rs) if rs else 0.0
        out[f"median_day_{name}"] = days[len(days) // 2] if days else ""
    return out


def _day(v) -> str:
    return "-" if v == "" else str(v)


def _frac(rs: list[dict]) -> float:
    return sum(int(r["alive"]) for r in rs) / len(rs) if rs else 0.0


def _surv_of(an: Analysis, ks: list[tuple], g: str) -> float:
    return _frac([an.cases[k][g] for k in ks if g in an.cases[k]])


def _mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def _key_of(rows: list[dict], group: str) -> str:
    return next(r["key"] for r in rows if r["group"] == group)


def _group_order(name: str) -> tuple:
    digits = "".join(ch for ch in name.split("#")[0] if ch.isdigit())
    return (0, int(digits), name) if digits else (1, 0, name)


def _num_or_str(v: str) -> tuple:
    try:
        return (0, float(v), "")
    except ValueError:
        return (1, 0.0, v)


def _md_table(headers: list[str], rows: list[tuple]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def _text_table(headers: list[str], rows: list[tuple]) -> str:
    cells = [headers, *[[str(x) for x in r] for r in rows]]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]

    def line(r: list[str]) -> str:  # first two columns left, numbers right
        return "  ".join(
            v.ljust(w) if i < 2 else v.rjust(w)
            for i, (v, w) in enumerate(zip(r, widths, strict=True))
        ).rstrip()

    rule = "-" * len(line(headers))
    return "\n".join([line(headers), rule, *(line(r) for r in cells[1:])]) + "\n"


# ---------------------------------------------------------------------- CLI
def parse(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Mini tournament: our player vs every other group.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--seeds",
        type=int,
        default=None,
        help="run on this many random oceans instead of the maps",
    )
    p.add_argument(
        "--seed-start", type=int, default=1, help="first seed (random oceans and maps)"
    )
    p.add_argument("--maps-dir", default=str(ROOT / "maps"))
    p.add_argument("--map-seeds", type=int, default=1, help="seeds per map")
    p.add_argument(
        "-S",
        "--lifespans",
        type=float,
        nargs="+",
        default=list(DEFAULT_LIFESPANS),
        help="lifespans in years",
    )
    p.add_argument(
        "-J",
        "--initial",
        type=int,
        nargs="+",
        default=list(DEFAULT_INITIAL),
        help="starting jellyfish",
    )
    p.add_argument(
        "-Y",
        "--years",
        type=float,
        nargs="+",
        default=list(DEFAULT_YEARS),
        help="simulation lengths in years",
    )
    p.add_argument(
        "-M",
        "--memory",
        type=int,
        nargs="+",
        default=[c.DEFAULT_MEMORY_BYTES],
        help="memory sizes in bytes",
    )
    p.add_argument(
        "--players",
        nargs="+",
        default=None,
        choices=list(PLAYERS),
        metavar="P",
        help="players in every run (default: every group, 1-10)",
    )
    p.add_argument("--ours", default="2", help="the player to report on")
    p.add_argument(
        "--max-pop",
        type=int,
        default=c.DEFAULT_MAX_POPULATION,
        help="per-group population cap",
    )
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--out", default=str(RESULTS_DIR), help="results folder")
    p.add_argument(
        "--resume",
        nargs="?",
        const="latest",
        metavar="CSV",
        help="continue an interrupted run: the newest CSV, or the one named",
    )
    p.add_argument(
        "--summary-only",
        nargs="?",
        const="latest",
        metavar="CSV",
        help="just reprint the overview of the newest CSV, or the one named",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="show players' own prints and crash tracebacks",
    )
    a = p.parse_args(argv)

    if a.players is None:
        a.players = [k for k in PLAYERS if k.isdigit()]
    if a.ours not in a.players:
        a.players.append(a.ours)
    for m in a.memory:
        if not c.MIN_MEMORY_BYTES <= m <= c.MAX_MEMORY_BYTES:
            p.error(f"-M {m}: must be in {c.MIN_MEMORY_BYTES}..{c.MAX_MEMORY_BYTES}")
    if min(a.lifespans) <= 0 or min(a.years) <= 0 or min(a.initial) < 1:
        p.error("-S and -Y must be > 0 and -J >= 1")
    if max(a.initial) > a.max_pop:
        p.error("--max-pop must be >= every -J")
    if round(max(a.years) * c.DAYS_PER_YEAR) > c.MAX_DAYS:
        p.error(f"-Y is limited to {c.MAX_DAYS // c.DAYS_PER_YEAR} years")
    a.memory = sorted(set(a.memory))
    a.lifespans = sorted(set(a.lifespans))
    a.initial = sorted(set(a.initial))
    a.years = sorted(set(a.years))
    if a.seeds is not None and a.seeds < 1:
        p.error("--seeds must be >= 1")
    a.out = Path(a.out)
    return a


class Progress:
    """One-line progress bar, redrawn in place; plain lines when not a terminal."""

    def __init__(self, total: int, already_done: int) -> None:
        self.total, self.done, self.new = total, already_done, 0
        self.start = time.time()
        self.last = ""
        self.live = sys.stdout.isatty()

    def advance(self, label: str) -> None:
        self.done += 1
        self.new += 1
        self.last = label
        if not self.live:
            print(f"  [{self.done}/{self.total}] {label}  {self._times()}", flush=True)

    def note(self, msg: str) -> None:
        """Print a message above the bar."""
        if self.live:
            sys.stdout.write("\r\033[K")
        print(msg, flush=True)

    def draw(self) -> None:
        if not self.live:
            return
        width = shutil.get_terminal_size((100, 20)).columns
        frac = self.done / self.total if self.total else 1.0
        filled = round(20 * frac)
        line = (
            f"[{'#' * filled}{'.' * (20 - filled)}] {self.done}/{self.total} "
            f"{frac:4.0%}  {self._times()}"
        )
        if self.last:
            line += f"  last: {self.last}"
        sys.stdout.write("\r\033[K" + line[: width - 1])
        sys.stdout.flush()

    def finish(self) -> None:
        if self.live:
            self.draw()
            sys.stdout.write("\n")
            sys.stdout.flush()

    def _times(self) -> str:
        elapsed = time.time() - self.start
        left = self.total - self.done
        eta = f"{_clock(elapsed / self.new * left)}" if self.new else "--:--"
        return f"elapsed {_clock(elapsed)}  ETA {eta}"


def _clock(seconds: float) -> str:
    m, sec = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def main(argv: list[str] | None = None) -> None:
    a = parse(argv)
    a.out.mkdir(parents=True, exist_ok=True)

    if a.summary_only:
        csv_path = find_csv(a.summary_only, a.out)
        print(write_reports(read_rows(csv_path), a.ours, csv_path))
        print_paths(csv_path)
        return

    if a.resume:
        csv_path = find_csv(a.resume, a.out)
        check_resume(read_rows(csv_path), a, csv_path)
    else:
        csv_path = new_csv_path(a.out)
    done = {tuple(r[k] for k in RUN_KEY) for r in read_rows(csv_path)}
    jobs = [j for j in make_jobs(a) if j.key() not in done]
    total = len(jobs) + len(done)
    print(
        f"{total} runs ({len(done)} already done), each {max(a.years):g} years with "
        f"{len(a.players)} players, cap {a.max_pop}, {a.workers} workers\n"
        f"Writing {csv_path}"
    )

    new_file = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
            f.flush()
        pool = ProcessPoolExecutor(max_workers=a.workers)
        bar = Progress(total, len(done))
        try:
            futures = {
                pool.submit(run_job, j, a.players, a.years, a.max_pop, not a.verbose): j
                for j in jobs
            }
            pending = set(futures)
            while pending:  # wake every second so the clock keeps ticking
                finished, pending = wait(
                    pending, timeout=1, return_when=FIRST_COMPLETED
                )
                for fut in finished:
                    j = futures[fut]
                    label = f"{j.map or 'random'} seed {j.seed} S{j.S:g} J{j.J} M{j.M}"
                    try:
                        rows = fut.result()
                    except Exception as e:  # noqa: BLE001 - keep the tournament going
                        bar.note(f"run failed: {label}: {e!r}")
                        bar.advance(f"{label} FAILED")
                        continue
                    writer.writerows(rows)
                    f.flush()
                    bar.advance(f"{label} ({rows[0]['run_seconds']}s)")
                bar.draw()
            bar.finish()
        except KeyboardInterrupt:
            f.flush()
            bar.finish()
            print(
                f"\nInterrupted. Finished runs are saved in {csv_path.name}; "
                "rerun with --resume to continue.",
                flush=True,
            )
            pool.shutdown(wait=False, cancel_futures=True)
            for proc in list(getattr(pool, "_processes", {}).values()):
                proc.terminate()  # workers may not have seen the Ctrl-C
            os._exit(130)
        pool.shutdown()

    print("\n" + write_reports(read_rows(csv_path), a.ours, csv_path))
    print_paths(csv_path)


def print_paths(csv_path: Path) -> None:
    lb_path, md_path = report_paths(csv_path)
    print(
        f"\nAll rows:    {csv_path}\nLeaderboard: {lb_path}\n"
        f"Details:     {md_path} (by config, head-to-head, oceans we lose)"
    )


if __name__ == "__main__":
    main()
