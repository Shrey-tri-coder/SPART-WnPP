"""
Version 1: Random Weather A* with Airship Orientation
-------------------------------------------------------
Baseline weather-aware path planner. Each grid cell is assigned
independent random weather (wind, turbulence, storm probability).
The airship's heading is tracked as part of the search state so
that sharp turns are penalized, approximating inertia.

Limitations (see docs/methodology.md):
- Weather is spatially uncorrelated (unrealistic atmosphere).
- Heuristic is not strictly admissible once weather weights are large,
  so returned paths are near-optimal rather than provably optimal.
"""

import heapq
import math
import random

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

RANDOM_SEED = 42  # fixed for reproducible demo output / output.png


def normalize_angle(angle_deg):
    """Wrap an angle to the range (-180, 180] so turn penalties reflect
    the true smaller rotation instead of counting the long way around."""
    return (angle_deg + 180) % 360 - 180


# -----------------------------
# Airship with orientation
# -----------------------------
class Airship:
    def __init__(self, width, height, max_turn=30):
        self.width = width
        self.height = height
        self.hw = width / 2.0
        self.hh = height / 2.0
        self.max_turn = max_turn  # degrees per step

    def get_rect(self, x, y, theta):
        return {"center": (x, y), "hw": self.hw, "hh": self.hh, "theta": theta}


# -----------------------------
# Random weather field
# -----------------------------
class WeatherField:
    def __init__(self, rows, cols):
        self.rows, self.cols = rows, cols
        self.data = [[self._random_weather() for _ in range(cols)] for _ in range(rows)]

    def _random_weather(self):
        return {
            "avg_wind": random.uniform(-1, 2),
            "turbulence": random.uniform(0, 1),
            "storm": random.random() < 0.05,
            "uncertainty": random.uniform(0, 1),
        }

    def calculate_transition_cost(self, i, j, energy_weight, turn_angle=0):
        """Cost of moving into cell (i, j).

        energy_weight: scales how heavily forecast uncertainty is
            penalized (stand-in for how conservative/energy-constrained
            the airship's flight plan needs to be).
        turn_angle: heading change required to reach this cell, in degrees.
        """
        w = self.data[i][j]
        if w["storm"]:
            return float("inf")
        turn_penalty = 0.05 * abs(turn_angle)
        return 1.0 + w["avg_wind"] + energy_weight * w["uncertainty"] + 5 * w["turbulence"] + turn_penalty


# -----------------------------
# Cell for A* with orientation
# -----------------------------
class Cell:
    def __init__(self):
        self.parent_i = 0
        self.parent_j = 0
        self.g = float("inf")
        self.h = 0
        self.f = float("inf")
        self.theta = 0  # heading used to reach this cell


# -----------------------------
# A* search with orientation state
# -----------------------------
def a_star_search(grid, src, dest, airship, energy_weight, weather=None):
    directions = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    rows, cols = len(grid), len(grid[0])
    if weather is None:
        weather = WeatherField(rows, cols)

    cells = [[Cell() for _ in range(cols)] for _ in range(rows)]
    si, sj = src
    cells[si][sj].g = 0
    cells[si][sj].h = 0
    cells[si][sj].f = 0
    cells[si][sj].parent_i = si
    cells[si][sj].parent_j = sj
    cells[si][sj].theta = 0

    open_list = [(0, si, sj)]
    closed = [[False] * cols for _ in range(rows)]

    while open_list:
        f, i, j = heapq.heappop(open_list)
        if closed[i][j]:
            # Stale heap entry from an earlier, worse f-value; skip it.
            continue
        closed[i][j] = True
        current_cell = cells[i][j]

        if (i, j) == dest:
            return trace_path(cells, dest, weather, rows, cols)

        for di, dj in directions:
            ni, nj = i + di, j + dj
            if not (0 <= ni < rows and 0 <= nj < cols) or closed[ni][nj]:
                continue

            new_theta = math.degrees(math.atan2(dj, di))
            turn_angle = normalize_angle(new_theta - current_cell.theta)

            step_cost = math.hypot(di, dj) * weather.calculate_transition_cost(
                ni, nj, energy_weight, turn_angle
            )

            g_new = current_cell.g + step_cost
            h_new = math.hypot(dest[0] - ni, dest[1] - nj)
            f_new = g_new + h_new

            next_cell = cells[ni][nj]
            if f_new < next_cell.f:
                next_cell.f = f_new
                next_cell.g = g_new
                next_cell.h = h_new
                next_cell.parent_i = i
                next_cell.parent_j = j
                next_cell.theta = new_theta
                heapq.heappush(open_list, (f_new, ni, nj))

    print("Destination not reachable")
    return []


# -----------------------------
# Path reconstruction + plotting
# -----------------------------
def trace_path(cells, dest, weather, rows, cols):
    path = []
    i, j = dest
    while not (cells[i][j].parent_i == i and cells[i][j].parent_j == j):
        path.append((i, j))
        i, j = cells[i][j].parent_i, cells[i][j].parent_j
    path.append((i, j))
    path.reverse()

    fig, ax = plt.subplots(figsize=(8, 8))
    for r in range(rows):
        for c in range(cols):
            w = weather.data[r][c]
            color = None
            if w["storm"]:
                color = "red"
            elif w["turbulence"] > 0.7:
                color = "orange"
            elif w["avg_wind"] < 0:
                color = "blue"
            if color:
                ax.add_patch(Rectangle((c, r), 1, 1, color=color, alpha=0.3))

    xs = [pt[1] for pt in path]
    ys = [pt[0] for pt in path]
    ax.plot(xs, ys, "g-", linewidth=2, label="Planned Path")
    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.invert_yaxis()
    ax.set_title("V1: Random Weather A* with Airship Orientation")
    plt.grid(True)
    plt.legend()
    plt.savefig("output.png", dpi=150, bbox_inches="tight")
    plt.show()
    return path


# -----------------------------
# Main
# -----------------------------
def main():
    random.seed(RANDOM_SEED)

    rows, cols = 30, 30
    grid = [[1] * cols for _ in range(rows)]
    airship = Airship(width=2.0, height=4.0)
    src = (0, 0)
    dest = (25, 25)
    energy_weight = 3.0

    weather = WeatherField(rows, cols)
    path = a_star_search(grid, src, dest, airship, energy_weight, weather)

    if path:
        print(f"Path length: {len(path)}")
        for idx, (r, c) in enumerate(path):
            print(f"{idx + 1}: row={r}, col={c}")


if __name__ == "__main__":
    main()
