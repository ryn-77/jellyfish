"""Dynamic high-memory strategy for Group 4 (32 to 1,024 bytes).

Extends Group 4's earlier experiments (dead reckoning, two-current routing,
boundary circle fitting, and a visited-cell grid) into one unified policy
whose map resolution grows automatically with `len(s.memory)`:

  - 32 B+ : Dead-reckoned (x, y) position, 4 exact headings, 3 zone centers,
            eat-day counter (mod-10 early summer departure), short-lifespan
            birth-delay guard, and a cached exact two-current route solver.
  - 64 B+ : +2 boundary crossings per zone for 3-point circle fitting (F, B, P).
  - 80 B+ : +Dynamically sized visited-cell bit grid using all remaining bytes
            (`side = isqrt(8 * (size - 64))`) to steer exploration to new water.
"""

from __future__ import annotations

from math import ceil, cos, floor, hypot, isqrt, sin, sqrt, tau
from struct import Struct

from core.action import Action
from core.constants import CURRENT_SPEEDS, OCEAN_SIZE, ZONE_RADIUS
from core.depth import Depth
from core.geometry import torus_delta as _delta
from core.geometry import torus_distance as _dist
from core.seasons import Season
from core.snapshot import JellyfishSnapshot

_OCEAN = float(OCEAN_SIZE)
_RADIUS = float(ZONE_RADIUS)
_RADIUS_SQ = _RADIUS * _RADIUS
_SCALE16 = 65536.0 / _OCEAN
_INV16 = _OCEAN / 65536.0
_ANGLE_TO_U16 = 65536.0 / 360.0
_U16_TO_RAD = tau / 65536.0

_DEPTHS = tuple(Depth)
_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
_ZF, _ZB, _ZP = 0, 1, 2
_DEST_NONE, _DEST_FOOD, _DEST_BREED, _DEST_EXPLORE = 0, 1, 2, 3

# Memory layout:
#   0..3   pos (2H)          4..11  headings (4H)       12..23 F/B/P centers (3x2H)
#   24     known|last_z|init 25     zstates|dest        26     eat_tot|season
#   27     summer_feed       28     d1|d2               29..30 rt1, rt2
#   31     cross_counts      32..55 6 crossings (64 B+) 56..63 reserved
#   64..   Dynamic visited-cell bit grid (80 B+)
_PT = Struct("<2H")
_HEAD = Struct("<4H")
_CROSS_OFF = 32
_GRID_OFF = 64


def _first_turn(s: JellyfishSnapshot) -> bool:
    """True on founder Day 1 or on an offspring's first active day."""
    return s.age_days == 0 or (
        s.age_days == 1 and (s.birth_year, s.birth_day_of_year) != (1, 1)
    )


def _step(
    x: float, y: float, vel: tuple[float, float], k: float = 1.0
) -> tuple[float, float]:
    return (x + k * vel[0]) % _OCEAN, (y + k * vel[1]) % _OCEAN


def _dist_sq(x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = _delta(x1, x2), _delta(y1, y2)
    return dx * dx + dy * dy


def _read_pt(mem: bytearray, off: int) -> tuple[float, float]:
    x, y = _PT.unpack_from(mem, off)
    return x * _INV16, y * _INV16


def _write_pt(mem: bytearray, off: int, x: float, y: float) -> None:
    ix = round((x % _OCEAN) * _SCALE16) & 0xFFFF
    iy = round((y % _OCEAN) * _SCALE16) & 0xFFFF
    _PT.pack_into(mem, off, ix, iy)


def _grid_side(size: int) -> int:
    """Largest square visited-cell grid that fits after the 64-byte header."""
    if size < 80:
        return 0
    return isqrt(8 * (size - _GRID_OFF))


def _grid_bit(side: int, x: float, y: float) -> tuple[int, int]:
    """Return (byte_index, bit_mask) for position (x, y) on the visited grid."""
    col = min(side - 1, int((x % _OCEAN) * side / _OCEAN))
    row = min(side - 1, int((y % _OCEAN) * side / _OCEAN))
    byte, bit = divmod(row * side + col, 8)
    return _GRID_OFF + byte, 1 << bit


def _fit_circle_3pt(
    p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float]
) -> tuple[float, float] | None:
    """Intersect radius-200 circles through p1, p2 and pick the one matching p3."""
    dx, dy = _delta(p1[0], p2[0]), _delta(p1[1], p2[1])
    chord = hypot(dx, dy)
    if not 60.0 <= chord <= 390.0:
        return None
    h = sqrt(max(0.0, _RADIUS_SQ - (chord * 0.5) ** 2)) / chord
    mx, my = p1[0] + dx * 0.5, p1[1] + dy * 0.5
    cands = (
        ((mx - h * dy) % _OCEAN, (my + h * dx) % _OCEAN),
        ((mx + h * dy) % _OCEAN, (my - h * dx) % _OCEAN),
    )
    errs = [abs(_dist(cx, cy, p3[0], p3[1]) - _RADIUS) for cx, cy in cands]
    best = int(errs[1] < errs[0])
    if errs[best] <= 26.0 and errs[1 - best] - errs[best] > 26.0:
        return cands[best]
    return None


def _analyze_currents(headings: list[float]) -> tuple[bool, bool]:
    """Return (can_hover, narrow_cone) from the four current headings."""
    angs = sorted(a % 360.0 for a in headings)
    max_gap = max(*(angs[i + 1] - angs[i] for i in range(3)), 360.0 + angs[0] - angs[3])
    has_opposite = any(
        abs(((a - b + 180.0) % 360.0) - 180.0) >= 165.0
        for i, a in enumerate(angs)
        for b in angs[i + 1 :]
    )
    return (max_gap < 175.0 or has_opposite), (360.0 - max_gap) <= 95.0


def _leg_predator_days(
    x0: float,
    y0: float,
    vel: tuple[float, float],
    days: int,
    pred: tuple[float, float],
    pred_r: float,
) -> float:
    """Estimate how many days a straight drift leg spends inside the predator zone."""
    if days <= 0:
        return 0.0
    vx, vy = vel
    spd2 = vx * vx + vy * vy
    speed = sqrt(spd2)
    # Split long legs into <= 440 km pieces so each piece checks one torus wrap.
    chunk = max(1, int(440.0 / max(1e-3, speed)))
    r2, total = pred_r * pred_r, 0.0
    for t0 in range(0, days, chunk):
        dt = min(chunk, days - t0)
        mx, my = _step(x0, y0, vel, t0 + 0.5 * dt)
        pmx, pmy = _delta(mx, pred[0]), _delta(my, pred[1])
        u = (pmx * vx + pmy * vy) / spd2
        perp2 = (pmx - u * vx) ** 2 + (pmy - u * vy) ** 2
        if perp2 < r2:
            half_chord = sqrt(r2 - perp2) / speed
            lo, hi = max(-0.5 * dt, u - half_chord), min(0.5 * dt, u + half_chord)
            if hi > lo:
                total += hi - lo
    return total


def _safe_target(
    zx: float,
    zy: float,
    pred: tuple[float, float] | None,
    pred_r: float,
    can_hover: bool,
    deep_vel: tuple[float, float],
    fitted: bool,
) -> tuple[float, float]:
    """Shift destination away from Predator, and slightly upwind if currents cannot hover."""
    tx, ty = zx, zy
    if pred is not None:
        dx, dy = _delta(pred[0], zx), _delta(pred[1], zy)
        sep = hypot(dx, dy)
        if sep < _RADIUS + pred_r + 20.0:
            ux, uy = (dx / sep, dy / sep) if sep > 1.0 else (1.0, 0.0)
            shift = min(140.0 if fitted else 65.0, max(0.0, pred_r + 65.0 - sep))
            tx, ty = _step(zx, zy, (ux, uy), shift)
    if not can_hover and fitted:
        dspd = hypot(deep_vel[0], deep_vel[1])
        upwind = (-deep_vel[0] / dspd, -deep_vel[1] / dspd)
        for amt in (120.0, 80.0, 40.0):
            cx, cy = _step(zx, zy, upwind, amt)
            if pred and _dist(cx, cy, pred[0], pred[1]) < pred_r + 18.0:
                dx, dy = _delta(pred[0], cx), _delta(pred[1], cy)
                sep = hypot(dx, dy)
                if sep > 1.0:
                    cx, cy = _step(cx, cy, (dx / sep, dy / sep), pred_r + 22.0 - sep)
            if _dist(cx, cy, zx, zy) <= _RADIUS - 25.0 and (
                pred is None or _dist(cx, cy, pred[0], pred[1]) >= pred_r + 12.0
            ):
                return cx, cy
    return tx, ty


def _solve_two_current(
    x: float,
    y: float,
    gx: float,
    gy: float,
    arr_r: float,
    vels: list[tuple[float, float]],
    pred: tuple[float, float] | None,
    pred_r: float,
    narrow: bool,
) -> tuple[list[tuple[int, int]], float] | None:
    """Solve for the fastest 1- or 2-current route to (gx, gy), avoiding Predator.

    Solves the 2x2 system `t_i * v_i + t_j * v_j = (dx, dy)` across torus
    wraparound offsets and compares both leg orders (`i -> j` and `j -> i`).
    """
    bdx, bdy = _delta(x, gx), _delta(y, gy)
    if hypot(bdx, bdy) <= arr_r:
        return [], 0.0
    if pred is not None:
        arr_r = min(arr_r, max(18.0, _dist(gx, gy, pred[0], pred[1]) - pred_r - 8.0))

    pred_weight = 26.0
    wraps = range(-3, 4) if narrow else range(-2, 3)
    all_1d = all(
        abs(vels[i][0] * vels[j][1] - vels[i][1] * vels[j][0]) < 1e-2 for i, j in _PAIRS
    )
    hit_r = max(arr_r, _RADIUS - 5.0) if all_1d else arr_r
    hit_r2 = hit_r * hit_r
    best_score, best_legs, best_days = 1e9, None, 1e9

    # 1) Single-current direct hits
    for d, vel in enumerate(vels):
        vx, vy = vel
        spd2 = vx * vx + vy * vy
        spd = sqrt(spd2)
        for kx in wraps:
            dx_wrap = bdx + kx * _OCEAN
            for ky in wraps:
                dy_wrap = bdy + ky * _OCEAN
                t_c = (dx_wrap * vx + dy_wrap * vy) / spd2
                if t_c <= 0.0 or t_c - hit_r / spd >= best_score:
                    continue
                perp2 = ((dx_wrap * vy - dy_wrap * vx) ** 2) / spd2
                if perp2 > hit_r2:
                    continue
                days = (
                    max(1, round(t_c))
                    if all_1d
                    else max(1, ceil(t_c - sqrt(hit_r2 - perp2) / spd))
                )
                if days > 240 or days >= best_score:
                    continue
                p_days = (
                    _leg_predator_days(x, y, vel, days, pred, pred_r) if pred else 0.0
                )
                score = days + pred_weight * p_days
                if score < best_score:
                    best_score, best_legs, best_days = score, [(d, days)], float(days)

    # 2) Two-current pairs: solve t_i * v_i + t_j * v_j = (dx_wrap, dy_wrap)
    for i, j in _PAIRS:
        vix, viy = vels[i]
        vjx, vjy = vels[j]
        det = vix * vjy - viy * vjx
        if abs(det) < 1e-2:
            continue
        inv_det = 1.0 / det
        for kx in wraps:
            dx_wrap = bdx + kx * _OCEAN
            for ky in wraps:
                dy_wrap = bdy + ky * _OCEAN
                ti = (dx_wrap * vjy - dy_wrap * vjx) * inv_det
                tj = (vix * dy_wrap - viy * dx_wrap) * inv_det
                if ti < -0.2 or tj < -0.2:
                    continue
                days_i = max(0, round(max(0.0, ti)))
                days_j = max(0, round(max(0.0, tj)))
                total_days = days_i + days_j
                if total_days == 0 or total_days > 240 or total_days >= best_score:
                    continue
                orders = [[(d, n) for d, n in ((i, days_i), (j, days_j)) if n > 0]]
                if pred and days_i and days_j:
                    orders.append([(j, days_j), (i, days_i)])
                for legs in orders:
                    p_days = 0.0
                    if pred:
                        cx, cy = x, y
                        for leg_d, leg_n in legs:
                            p_days += _leg_predator_days(
                                cx, cy, vels[leg_d], leg_n, pred, pred_r
                            )
                            cx, cy = _step(cx, cy, vels[leg_d], leg_n)
                        if _dist(cx, cy, pred[0], pred[1]) <= pred_r:
                            p_days += 1.5
                    score = total_days + pred_weight * p_days
                    if score < best_score:
                        best_score, best_legs, best_days = (
                            score,
                            legs,
                            float(total_days),
                        )
                    if p_days == 0.0:
                        break

    return (best_legs, best_days) if best_legs is not None else None


def _explore_legs(
    mem: bytearray,
    side: int,
    x: float,
    y: float,
    vels: list[tuple[float, float]],
    pred: tuple[float, float] | None,
    pred_r: float,
    narrow: bool,
    rng,
) -> list[tuple[int, int]]:
    """Route toward an unvisited grid cell (80 B+), or run a 2-leg sweep."""
    if side > 0:
        # Sample random ocean spots and pick an unvisited, predator-free target.
        for _ in range(20):
            gx = rng.uniform(0.0, _OCEAN)
            gy = rng.uniform(0.0, _OCEAN)
            byte, mask = _grid_bit(side, gx, gy)
            if mem[byte] & mask:
                continue
            if pred and _dist(gx, gy, pred[0], pred[1]) < pred_r + 40.0:
                continue
            plan = _solve_two_current(x, y, gx, gy, 55.0, vels, pred, pred_r, narrow)
            if plan and plan[0]:
                return plan[0]

    vx0, vy0 = vels[0]
    perp_depth = max((1, 2, 3), key=lambda d: abs(vx0 * vels[d][1] - vy0 * vels[d][0]))
    perp_speed = abs(vx0 * vels[perp_depth][1] - vy0 * vels[perp_depth][0]) / 40.0
    if perp_speed <= 0.5:
        rev = next((d for d in (1, 2, 3) if vels[d][0] * vx0 + vels[d][1] * vy0 < 0), 0)
        if rng.random() < 0.5:
            return [(0, 26)]
        return [(rev, min(60, ceil(1000 / CURRENT_SPEEDS[rev])))]
    shift_days = max(2, min(55, round(rng.uniform(120.0, 440.0) / perp_speed)))
    sweep_days = rng.randint(16, 25)
    if rng.random() < 0.5:
        return [(perp_depth, shift_days), (0, sweep_days)]
    return [(0, sweep_days), (perp_depth, shift_days)]


def choose_action(s: JellyfishSnapshot, lifetime_days: int, rng) -> Action:
    """Dynamic high-memory policy for len(s.memory) >= 32."""
    mem = s.memory
    size = len(mem)
    use_crossings = size >= 64
    side = _grid_side(size)

    x16, y16 = _PT.unpack_from(mem, 0)
    headings_u16 = list(_HEAD.unpack_from(mem, 4))
    known_mask, zone_state, eat_meta, summer_feed = mem[24], mem[25], mem[26], mem[27]
    route_depths, rt1, rt2, cross_cnt = mem[28], mem[29], mem[30], mem[31]

    first = _first_turn(s)
    last_zones, known_depths = (known_mask >> 4) & 7, known_mask & 15
    z_states = [zone_state & 3, (zone_state >> 2) & 3, (zone_state >> 4) & 3]
    route_dest = (zone_state >> 6) & 3
    eat_total, last_season = eat_meta & 31, (eat_meta >> 5) & 3

    # 1. Dead-reckon position; reset per-fish counters on first turn
    vx_p, vy_p = s.velocity
    if first:
        eat_total = summer_feed = rt1 = rt2 = 0
        last_season, route_dest = int(s.season), _DEST_NONE
        if not (known_mask & 128):
            x16 = y16 = 0
        x = prev_x = x16 * _INV16
        y = prev_y = y16 * _INV16
    else:
        prev_x, prev_y = x16 * _INV16, y16 * _INV16
        x16 = (x16 + floor(vx_p * _SCALE16 + rng.random())) & 0xFFFF
        y16 = (y16 + floor(vy_p * _SCALE16 + rng.random())) & 0xFFFF
        x, y = x16 * _INV16, y16 * _INV16

    if last_season == int(Season.SUMMER) and int(s.season) != int(Season.SUMMER):
        summer_feed = 0
    last_season = int(s.season)

    # Mark visited cell on the dynamic grid while still searching for Feeding
    if side > 0 and z_states[_ZF] == 0:
        byte, mask = _grid_bit(side, x, y)
        mem[byte] |= mask

    # 2. Record current heading & reconstruct velocities
    d_cur = int(s.depth)
    headings_u16[d_cur] = round(s.heading * _ANGLE_TO_U16) & 0xFFFF
    known_depths |= 1 << d_cur
    vels, headings_deg = [(0.0, 0.0)] * 4, [0.0] * 4
    for d in range(4):
        if d == d_cur:
            vels[d], headings_deg[d] = s.velocity, s.heading
        elif known_depths & (1 << d):
            ang = headings_u16[d] * _U16_TO_RAD
            spd = CURRENT_SPEEDS[d]
            vels[d] = (spd * sin(ang), -spd * cos(ang))
            headings_deg[d] = headings_u16[d] * (360.0 / 65536.0)

    centers: list[tuple[float, float] | None] = [
        _read_pt(mem, 12 + 4 * z) if z_states[z] else None for z in range(3)
    ]
    in_flags = (s.in_feeding_zone, s.in_breeding_zone, s.in_predator_zone)

    # 3. Update zone centers (initial guess, 3-crossing circle fit, boundary check)
    spd_p = hypot(vx_p, vy_p)
    for z in range(3):
        inside_z, was_in = in_flags[z], bool(last_zones & (1 << z))
        if z_states[z] == 0 and inside_z:
            inset = (
                (90.0 if z == _ZP else 70.0) if (not first and spd_p > 1e-3) else 0.0
            )
            centers[z] = _step(x, y, s.velocity, inset / spd_p) if inset else (x, y)
            z_states[z] = 1
            if z == _ZF and route_dest == _DEST_EXPLORE:
                rt1 = rt2 = 0
                route_dest = _DEST_NONE

        if use_crossings and not first and was_in != inside_z and spd_p > 1e-3:
            mx, my = _step(prev_x, prev_y, s.velocity, 0.5)
            cnt, off = (cross_cnt >> (2 * z)) & 3, _CROSS_OFF + z * 8
            if cnt == 0:
                _write_pt(mem, off, mx, my)
                cross_cnt = (cross_cnt & ~(3 << (2 * z))) | (1 << (2 * z))
            elif cnt == 1:
                p1 = _read_pt(mem, off)
                if 60.0 <= _dist(mx, my, p1[0], p1[1]) <= 385.0:
                    _write_pt(mem, off + 4, mx, my)
                    cross_cnt = (cross_cnt & ~(3 << (2 * z))) | (2 << (2 * z))
            else:
                fit = _fit_circle_3pt(
                    _read_pt(mem, off), _read_pt(mem, off + 4), (mx, my)
                )
                if fit is not None:
                    centers[z], z_states[z] = fit, 3

        if centers[z] is not None:
            cx, cy = centers[z]
            dc = _dist(x, y, cx, cy)
            if z_states[z] == 3:
                if (inside_z and dc > _RADIUS + 28) or (
                    not inside_z and dc < _RADIUS - 28
                ):
                    z_states[z] = 2
            elif inside_z and dc > _RADIUS + 5.0:
                centers[z] = _step(
                    x, y, (_delta(x, cx), _delta(y, cy)), 0.92 * _RADIUS / dc
                )
            elif not inside_z and dc < _RADIUS - 5.0:
                dx = _delta(x, cx) if dc >= 2.0 else (-vx_p if spd_p > 1e-3 else 1.0)
                dy = _delta(y, cy) if dc >= 2.0 else (-vy_p if spd_p > 1e-3 else 0.0)
                centers[z] = _step(
                    x, y, (dx, dy), 1.08 * _RADIUS / max(1.0, hypot(dx, dy))
                )

    def _finish(depth_idx: int, eat_f: bool, repro_f: bool) -> Action:
        nonlocal eat_total, summer_feed
        if eat_f and s.season == Season.SUMMER and s.in_feeding_zone:
            if eat_total >= 30:
                summer_feed = min(90, summer_feed + 1)
            else:
                eat_total += 1
        _PT.pack_into(mem, 0, x16, y16)
        _HEAD.pack_into(mem, 4, *headings_u16)
        for z, c in enumerate(centers):
            if c is not None:
                _write_pt(mem, 12 + 4 * z, c[0], c[1])
            else:
                _PT.pack_into(mem, 12 + 4 * z, 0, 0)
        zone_bits = (
            int(s.in_feeding_zone)
            | (int(s.in_breeding_zone) << 1)
            | (int(s.in_predator_zone) << 2)
        )
        mem[24] = (known_depths & 15) | (zone_bits << 4) | 128
        mem[25] = (
            (z_states[0] & 3)
            | ((z_states[1] & 3) << 2)
            | ((z_states[2] & 3) << 4)
            | ((route_dest & 3) << 6)
        )
        mem[26] = (eat_total & 31) | ((last_season & 3) << 5)
        mem[27], mem[28], mem[29], mem[30], mem[31] = (
            summer_feed,
            route_depths,
            rt1,
            rt2,
            cross_cnt,
        )
        return Action(depth=_DEPTHS[depth_idx], eat=eat_f, reproduce=repro_f)

    def _safe_step(d: int) -> bool:
        if pred is None:
            return True
        nx, ny = _step(x, y, vels[d])
        return _dist(nx, ny, pred[0], pred[1]) > pred_r

    def _use_cached(dest: int) -> int | None:
        nonlocal rt1, rt2
        if route_dest != dest or not (rt1 or rt2):
            return None
        d_step = (route_depths & 3) if rt1 else ((route_depths >> 2) & 3)
        if _safe_step(d_step):
            if rt1:
                rt1 -= 1
            else:
                rt2 -= 1
            return d_step
        rt1 = rt2 = 0
        return None

    def _store_route(dest: int, legs: list[tuple[int, int]]) -> int:
        nonlocal route_dest, route_depths, rt1, rt2
        d1, t1 = legs[0][0], min(255, legs[0][1])
        d2, t2 = (legs[1][0], min(255, legs[1][1])) if len(legs) > 1 else (d1, 0)
        route_dest, route_depths = dest, (d1 & 3) | ((d2 & 3) << 2)
        rt1, rt2 = max(0, t1 - 1), t2
        return d1

    # 4. Eat / reproduce flags (including short-lifespan birth-delay guard)
    eat = s.season == Season.SUMMER and s.in_feeding_zone
    reproduce = (
        s.season == Season.WINTER
        and s.in_breeding_zone
        and not s.in_predator_zone
        and s.reproduction_capacity > 0
    )
    if (
        reproduce
        and lifetime_days < 375
        and s.day_of_year < 271 + (375 - lifetime_days)
        and (lifetime_days - s.age_days) > s.reproduction_capacity + 3
    ):
        reproduce = False

    # 5. Survey all 4 depths on Days 1..4
    if known_depths != 15:
        if s.in_predator_zone:
            return _finish(0, eat, reproduce)
        nxt = next(d for d in range(4) if not (known_depths & (1 << d)))
        return _finish(nxt, eat, reproduce)

    can_hover, narrow = _analyze_currents(headings_deg)
    pred = centers[_ZP]
    pred_r = _RADIUS + (16.0 if z_states[_ZP] == 3 else 32.0)

    # 6. Goal selection (+ free mod-10 early Summer departure)
    want_breed = (
        s.season in (Season.FALL, Season.WINTER) and s.reproduction_capacity > 0
    )
    if (
        not want_breed
        and s.season == Season.SUMMER
        and eat_total >= 30
        and summer_feed >= 10
        and (summer_feed % 10) + (181 - s.day_of_year) < 10
    ):
        want_breed = True

    tz, tdest = (_ZB, _DEST_BREED) if want_breed else (_ZF, _DEST_FOOD)
    inside = s.in_breeding_zone if want_breed else s.in_feeding_zone
    tc = centers[tz]

    # 7. Predator escape: exit Predator in minimum days
    if s.in_predator_zone:
        rt1 = rt2 = 0
        route_dest = _DEST_NONE
        if pred is None:
            return _finish(0, eat, reproduce)
        rx, ry = _delta(pred[0], x), _delta(pred[1], y)
        c_eq = rx * rx + ry * ry - pred_r * pred_r

        def _exit_days(d: int) -> float:
            vx, vy = vels[d]
            b = rx * vx + ry * vy
            if c_eq >= 0.0:
                return 1.0 if b > 0.0 else 3.0
            spd2 = vx * vx + vy * vy
            return (-b + sqrt(max(0.0, b * b - spd2 * c_eq))) / spd2

        return _finish(min(range(4), key=_exit_days), eat, reproduce)

    all_1d = all(
        abs(vels[i][0] * vels[j][1] - vels[i][1] * vels[j][0]) < 1e-2 for i, j in _PAIRS
    )

    # 8. Inside target zone -> hold safely inside Z \ P
    if inside:
        rt1 = rt2 = 0
        route_dest = _DEST_NONE
        if (tc is None or not can_hover) and _safe_step(3):
            return _finish(3, eat, reproduce)
        safe_pt = (
            tc
            if all_1d
            else _safe_target(
                tc[0], tc[1], pred, pred_r, can_hover, vels[3], z_states[tz] >= 2
            )
        )
        safe_in = [
            (d, *_step(x, y, vels[d]))
            for d in range(4)
            if _safe_step(d)
            and _dist(*_step(x, y, vels[d]), tc[0], tc[1]) <= _RADIUS - 5
        ]
        if safe_in:
            best = min(
                safe_in,
                key=lambda it: (
                    _dist_sq(it[1], it[2], safe_pt[0], safe_pt[1])
                    + 0.35 * CURRENT_SPEEDS[it[0]] ** 2
                ),
            )[0]
            return _finish(best, eat, reproduce)
        return _finish(3, eat, reproduce)

    # 9. Target UNKNOWN -> explore using visited-cell grid (80 B+) or 2-leg sweep
    if tc is None:
        cached = _use_cached(_DEST_EXPLORE)
        if cached is not None:
            return _finish(cached, eat, reproduce)
        legs = _explore_legs(
            mem, side if tz == _ZF else 0, x, y, vels, pred, pred_r, narrow, rng
        )
        return _finish(_store_route(_DEST_EXPLORE, legs), eat, reproduce)

    # 10. Target KNOWN, outside -> cached route + off-season pacing + 2-current solver
    if tz == _ZF and s.season == Season.SPRING:
        days_open = 91 - s.day_of_year
    elif tz == _ZB and s.season == Season.FALL:
        days_open = 271 - s.day_of_year
    else:
        days_open = 0

    if can_hover or days_open <= 6 or rt1 + rt2 >= days_open - 6:
        cached = _use_cached(tdest)
        if cached is not None:
            return _finish(cached, eat, reproduce)

    if _dist(x, y, tc[0], tc[1]) < 35.0:
        centers[tz], z_states[tz], rt1, rt2, route_dest = None, 0, 0, 0, _DEST_NONE
        return _finish(0, eat, reproduce)

    safe_pt = (
        tc
        if all_1d
        else _safe_target(
            tc[0], tc[1], pred, pred_r, can_hover, vels[3], z_states[tz] >= 2
        )
    )
    open_now = (tz == _ZF and s.season == Season.SUMMER) or (
        tz == _ZB and s.season == Season.WINTER
    )
    arr_r = 95.0 if (open_now and pred is None) else 45.0
    plan = _solve_two_current(
        x, y, safe_pt[0], safe_pt[1], arr_r, vels, pred, pred_r, narrow
    )

    if (
        not can_hover
        and days_open > 6
        and plan is not None
        and plan[1] < days_open - 6
        and _safe_step(3)
    ):
        rt1 = rt2 = 0
        route_dest = _DEST_NONE
        return _finish(3, eat, reproduce)

    if plan is not None and plan[0]:
        return _finish(_store_route(tdest, plan[0]), eat, reproduce)

    def _greedy(d: int) -> float:
        nx, ny = _step(x, y, vels[d])
        return _dist_sq(nx, ny, safe_pt[0], safe_pt[1]) + (
            0.0 if _safe_step(d) else 1e7
        )

    return _finish(min(range(4), key=_greedy), eat, reproduce)
