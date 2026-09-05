"""
Version 2: Structured Weather Field A* with Airship Dynamics
--------------------------------------------------------------
Improves on Version 1 by replacing independent random weather with
spatially continuous fields: a wind gradient and a Gaussian
turbulence hotspot. The planner and environment are separated into
distinct classes for a more engineering-style architecture, and the
airship's heading/turn constraints are still tracked as search state.

Limitations (see docs/methodology.md):
- Wind is still a scalar magnitude, not a directional vector, so
  headwind/tailwind effects relative to the airship's heading are
  not modeled (see Version 3).
"""

import heapq
import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

RANDOM_SEED = 42  # fixed for reproducible demo output / output.png


def normalize_angle(angle_deg):
    """Wrap an angle to the range (-180, 180] so turn penalties reflect
    the true smaller rotation instead of counting the long way around."""
    return (angle_deg + 180) % 360 - 180


# -----------------------------
# 1. Airship Model
# -----------------------------
class Airship:
    def __init__(self, width=2.0, height=4.0, max_turn=30):
        self.width = width
        self.height = height
        self.hw = width / 2.0
        self.hh = height / 2.0
        self.max_turn = max_turn  # degrees per move


# -----------------------------
# 2. Grid Environment
# -----------------------------
class GridEnvironment:
    def __init__(self, rows, cols):
        self.rows = rows
        self.cols = cols
        self.terrain = np.ones((rows, cols))
        self.wind = np.zeros((rows, cols))
        self.turbulence = np.zeros((rows, cols))
        self.obstacles = np.zeros((rows, cols))

    def load_synthetic_weather(self):
        for i in range(self.rows):
            for j in range(self.cols):
                # Gradual wind (headwind/tailwind) that changes smoothly
                # with row position, instead of jumping randomly cell to cell.
                self.wind[i, j] = -0.5 + (i / self.rows) * 1.0
                # Turbulence peaks near a fixed hotspot.
                self.turbulence[i, j] = np.exp(
                    -((i - self.rows / 3) ** 2 + (j - self.cols / 3) ** 2) / 20
                )
                # Sparse random storm cells still act as hard obstacles.
                if np.random.rand() < 0.05:
                    self.obstacles[i, j] = 1

    def calculate_transition_cost(self, i, j, turn_angle=0, energy_weight=1.0):
        if self.obstacles[i, j]:
            return float("inf")
        turn_penalty = 0.05 * abs(turn_angle)
        return self.terrain[i, j] + self.wind[i, j] + 5 * self.turbulence[i, j] + energy_weight * turn_penalty


# -----------------------------
# 3. A* Cell
# -----------------------------
class Cell:
    def __init__(self):
        self.g = float("inf")
        self.h = 0
        self.f = float("inf")
        self.parent_i = 0
        self.parent_j = 0
        self.theta = 0


# -----------------------------
# 4. A* Planner
# -----------------------------
class AStarPlanner:
    def __init__(self, grid_env, airship, energy_weight=1.0):
        self.grid_env = grid_env
        self.airship = airship
        self.energy_weight = energy_weight
        self.directions = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]

    def plan_path(self, src, dest):
        rows, cols = self.grid_env.rows, self.grid_env.cols
        cells = [[Cell() for _ in range(cols)] for _ in range(rows)]
        si, sj = src
        cells[si][sj].g = 0
        cells[si][sj].h = 0
        cells[si][sj].f = 0
        cells[si][sj].parent_i = si
        cells[si][sj].parent_j = sj
        cells[si][sj].theta = 0

        open_list = [(0, si, sj)]
        closed = np.zeros((rows, cols), dtype=bool)

        while open_list:
            f, i, j = heapq.heappop(open_list)
            if closed[i, j]:
                continue
            closed[i, j] = True
            if (i, j) == dest:
                return self.reconstruct_path(cells, dest)

            current_theta = cells[i][j].theta
            for di, dj in self.directions:
                ni, nj = i + di, j + dj
                if not (0 <= ni < rows and 0 <= nj < cols) or closed[ni, nj]:
                    continue
                new_theta = math.degrees(math.atan2(dj, di))
                turn_angle = normalize_angle(new_theta - current_theta)
                step_cost = math.hypot(di, dj) * self.grid_env.calculate_transition_cost(
                    ni, nj, turn_angle, self.energy_weight
                )
                g_new = cells[i][j].g + step_cost
                h_new = math.hypot(dest[0] - ni, dest[1] - nj)
                f_new = g_new + h_new

                neighbor = cells[ni][nj]
                if f_new < neighbor.f:
                    neighbor.f = f_new
                    neighbor.g = g_new
                    neighbor.h = h_new
                    neighbor.parent_i = i
                    neighbor.parent_j = j
                    neighbor.theta = new_theta
                    heapq.heappush(open_list, (f_new, ni, nj))

        print("Destination not reachable")
        return []

    def reconstruct_path(self, cells, dest):
        path = []
        i, j = dest
        while not (cells[i][j].parent_i == i and cells[i][j].parent_j == j):
            path.append((i, j))
            i, j = cells[i][j].parent_i, cells[i][j].parent_j
        path.append((i, j))
        path.reverse()
        return path


# -----------------------------
# 5. Visualization with Waypoints
# -----------------------------
def visualize_path(grid_env, path):
    rows, cols = grid_env.rows, grid_env.cols
    fig, ax = plt.subplots(figsize=(10, 10))

    im1 = ax.imshow(grid_env.turbulence, cmap="Oranges", alpha=0.6, origin="upper")
    im2 = ax.imshow(grid_env.wind, cmap="Blues", alpha=0.4, origin="upper")

    for i in range(rows):
        for j in range(cols):
            if grid_env.obstacles[i, j]:
                ax.add_patch(Rectangle((j, i), 1, 1, color="red", alpha=0.8))

    if path:
        xs = [pt[1] + 0.5 for pt in path]
        ys = [pt[0] + 0.5 for pt in path]
        ax.plot(xs, ys, "g-", linewidth=2, label="Planned Path")
        for idx, (x, y) in enumerate(zip(xs, ys)):
            ax.plot(x, y, "ko")
            ax.text(x + 0.2, y + 0.2, str(idx + 1), fontsize=8, color="black")

    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.invert_yaxis()
    ax.set_title("V2: Structured Weather Field A* with Airship Dynamics")
    ax.grid(True)
    plt.colorbar(im1, ax=ax, fraction=0.03, label="Turbulence")
    plt.colorbar(im2, ax=ax, fraction=0.03, label="Wind")
    plt.legend()
    plt.savefig("output.png", dpi=150, bbox_inches="tight")
    plt.show()


# -----------------------------
# 6. Main
# -----------------------------
def main():
    np.random.seed(RANDOM_SEED)

    rows, cols = 30, 30
    grid_env = GridEnvironment(rows, cols)
    grid_env.load_synthetic_weather()

    airship = Airship(width=2.0, height=4.0)
    planner = AStarPlanner(grid_env, airship, energy_weight=3.0)

    src = (0, 0)
    dest = (25, 25)
    path = planner.plan_path(src, dest)
    print(f"Path length: {len(path)}")
    for idx, (r, c) in enumerate(path):
        print(f"Waypoint {idx + 1}: row={r}, col={c}")

    visualize_path(grid_env, path)


if __name__ == "__main__":
    main()
