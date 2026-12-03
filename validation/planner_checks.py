"""Independent checks of the three A* planners: heuristic admissibility (exact cost-to-go by
reverse Dijkstra), cheapest unit cost, turn penalties, negative edges, and a seed 0-99 sweep.
Run from the repo root or this folder; writes validation/planner_checks.json.
"""
import heapq
import importlib.util
import json
import math
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "Obstacle Avoidance" / "src"
DIRS8 = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, SRC / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


V1 = load("v1", "version_1_random_weather/random_weather_astar.py")
V2 = load("v2", "version_2_structured_weather/weather_field_astar.py")
V3 = load("v3", "version_3_vector_wind/vector_wind_astar.py")


def build_v1(seed, R=30, C=30):
    random.seed(seed)
    return V1.WeatherField(R, C)


def build_v2(seed, R=30, C=30):
    np.random.seed(seed)
    e = V2.GridEnvironment(R, C)
    e.load_synthetic_weather()
    return e


def cost_v1(w, ew=3.0):
    return lambda i, j, t: w.calculate_transition_cost(i, j, ew, t)


def cost_v2(e, ew=3.0):
    return lambda i, j, t: e.calculate_transition_cost(i, j, t, ew)


def cost_to_go_heading(R, C, dest, cf, norm):
    """Exact cost-to-go h*(i, j, theta_in) by backward Dijkstra over (cell, arrival heading)."""
    heads = sorted({math.degrees(math.atan2(dj, di)) for di, dj in DIRS8} | {0.0})
    INF = float("inf")
    dist = {}
    pq = []
    for th in heads:
        dist[(dest[0], dest[1], th)] = 0.0
        heapq.heappush(pq, (0.0, dest[0], dest[1], th))
    while pq:
        d, i, j, th_next = heapq.heappop(pq)
        if d > dist.get((i, j, th_next), INF) + 1e-12:
            continue
        # predecessor state (pi, pj, th_prev) moves into (i, j) with heading th_next
        di, dj = None, None
        for ddi, ddj in DIRS8:
            if abs(math.degrees(math.atan2(ddj, ddi)) - th_next) < 1e-9:
                di, dj = ddi, ddj
        if di is None:  # the synthetic 0.0 start heading at dest has no move
            continue
        pi, pj = i - di, j - dj
        if not (0 <= pi < R and 0 <= pj < C):
            continue
        for th_prev in heads:
            c = cf(i, j, norm(th_next - th_prev))
            if c == INF:
                continue
            nd = d + math.hypot(di, dj) * c
            if (pi, pj) == tuple(dest):
                continue
            if nd < dist.get((pi, pj, th_prev), INF) - 1e-12:
                dist[(pi, pj, th_prev)] = nd
                heapq.heappush(pq, (nd, pi, pj, th_prev))
    return dist


def admissibility_heading(R, C, dest, cf, norm):
    h_star = cost_to_go_heading(R, C, dest, cf, norm)
    over, total, worst = 0, 0, 0.0
    for (i, j, th), hs in h_star.items():
        if (i, j) == tuple(dest):
            continue
        h = math.hypot(dest[0] - i, dest[1] - j)
        total += 1
        if h > hs + 1e-9:
            over += 1
            worst = max(worst, h - hs)
    return {"states_checked": total, "states_where_h_exceeds_true_cost_to_go": over,
            "max_overestimate": round(worst, 4)}


def main():
    out = {}
    # ---- V1: per-seed lowest per-unit cell cost (no turn), negative step costs ----
    mins, neg = [], 0
    for s in range(100):
        w = build_v1(s)
        cells = [c for r in w.data for c in r if not c["storm"]]
        mins.append(min(1 + c["avg_wind"] + 3.0 * c["uncertainty"] + 5 * c["turbulence"] for c in cells))
        neg += sum(1 for c in cells if 1 + c["avg_wind"] + 3.0 * c["uncertainty"] + 5 * c["turbulence"] < 0)
    out["V1"] = {"min_unit_cost_no_turn_seed42": round(mins[42], 4),
                 "min_unit_cost_no_turn_over_seeds_0_99": [round(min(mins), 4), round(max(mins), 4)],
                 "seeds_with_min_unit_cost_below_1": sum(1 for x in mins if x < 1),
                 "negative_cell_costs_all_seeds": neg,
                 "first_move_turn_penalty_east_from_heading_0": cost_v1(build_v1(42))(0, 1, V1.normalize_angle(90.0 - 0.0)) -
                 cost_v1(build_v1(42))(0, 1, 0.0),
                 "admissibility_seed42": admissibility_heading(30, 30, (25, 25), cost_v1(build_v1(42)), V1.normalize_angle)}
    # ---- V2 ----
    mins2 = []
    for s in range(100):
        e = build_v2(s)
        mins2.append(float(np.min(np.where(e.obstacles == 1, np.inf, e.terrain + e.wind + 5 * e.turbulence))))
    e42 = build_v2(42)
    out["V2"] = {"min_unit_cost_no_turn_over_seeds_0_99": [round(min(mins2), 4), round(max(mins2), 4)],
                 "wind_range": [float(e42.wind.min()), float(e42.wind.max())],
                 "turbulence_peak_cell": [int(x) for x in np.unravel_index(np.argmax(e42.turbulence), e42.turbulence.shape)],
                 "negative_cell_costs_all_seeds": 0 if min(mins2) >= 0 else "check",
                 "first_move_turn_penalty_east_from_heading_0": cost_v2(e42)(0, 1, 90.0) - cost_v2(e42)(0, 1, 0.0),
                 "admissibility_seed42": admissibility_heading(30, 30, (25, 25), cost_v2(e42), V2.normalize_angle)}
    # ---- V3: exact cost-to-go by backward Bellman-Ford (negative edges), axis convention ----
    g = V3.WeatherGrid(10, 10)
    g.generate_test_weather()

    def edges(pen):
        E = []
        for i in range(10):
            for j in range(10):
                for di, dj in DIRS8:
                    ni, nj = i + di, j + dj
                    if 0 <= ni < 10 and 0 <= nj < 10:
                        E.append(((i, j), (ni, nj), math.hypot(di, dj) + pen(i, j, di, dj)))
        return E

    def bellman_to(E, dest):
        d = {(i, j): float("inf") for i in range(10) for j in range(10)}
        d[dest] = 0.0
        for _ in range(100):
            ch = False
            for a, b, c in E:
                if d[b] + c < d[a] - 1e-12:
                    d[a], ch = d[b] + c, True
            if not ch:
                break
        return d

    def bellman_from(E, src):
        d = {(i, j): float("inf") for i in range(10) for j in range(10)}
        par = {}
        d[src] = 0.0
        for _ in range(100):
            ch = False
            for a, b, c in E:
                if d[a] + c < d[b] - 1e-12:
                    d[b], par[b], ch = d[a] + c, a, True
            if not ch:
                break
        return d, par

    E = edges(g.calculate_wind_penalty)
    hs = bellman_to(E, (9, 9))
    over = [(k, math.hypot(9 - k[0], 9 - k[1]) - v) for k, v in hs.items() if k != (9, 9) and math.hypot(9 - k[0], 9 - k[1]) > v + 1e-9]

    # What-if: ERA5 convention (u eastward = +col, v northward = -row), same weights 0.3 and 5.
    def pen_era5(i, j, di, dj):
        u, v = g.wind_u[i, j], g.wind_v[i, j]
        mag = math.hypot(di, dj) + 1e-6
        east, north = dj / mag, -di / mag
        return 0.3 * (-(u * east + v * north)) + 5 * g.turbulence[i, j]

    E2 = edges(pen_era5)
    d2, par2 = bellman_from(E2, (0, 0))
    p, k = [(9, 9)], (9, 9)
    while k != (0, 0):
        k = par2[k]
        p.append(k)
    east_move = g.calculate_wind_penalty(0, 0, 0, 1) - 5 * g.turbulence[0, 0]
    south_move = g.calculate_wind_penalty(0, 0, 1, 0) - 5 * g.turbulence[0, 0]
    out["V3"] = {"admissibility": {"cells_checked": 99, "cells_where_h_exceeds_true_cost_to_go": len(over),
                                   "max_overestimate": round(max((x[1] for x in over), default=0.0), 4)},
                 "penalty_uses_cell": "current cell (i, j), not the cell being entered",
                 "headwind_term_at_(0,0)_moving_east_(0,+1)": round(east_move, 4),
                 "headwind_term_at_(0,0)_moving_down_rows_(+1,0)": round(south_move, 4),
                 "u_at_(0,0)": float(g.wind_u[0, 0]), "v_at_(0,0)": float(g.wind_v[0, 0]),
                 "whatif_ERA5_axes_optimum_cost": round(d2[(9, 9)], 4),
                 "whatif_ERA5_axes_optimal_path": [list(x) for x in reversed(p)],
                 "whatif_ERA5_axes_negative_edges": sum(1 for e in E2 if e[2] < 0)}
    (HERE / "planner_checks.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
