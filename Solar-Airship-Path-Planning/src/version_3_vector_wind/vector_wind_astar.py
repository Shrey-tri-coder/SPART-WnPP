"""
Version 3: Physics-Based Vector Wind A*
------------------------------------------
Replaces the scalar wind magnitude used in Versions 1-2 with a full
wind velocity vector field (u, v components). The cost of a move now
depends on whether it travels with or against the local wind
(tailwind vs. headwind), which is a closer approximation of how wind
actually affects real aircraft/airship energy consumption.

Limitations (see docs/methodology.md):
- Does not track airship heading/orientation or a turning constraint,
  so unlike Versions 1-2 the vehicle can change direction instantly
  between steps. This trades vehicle-dynamics realism for
  wind-physics realism.
"""

import heapq
import math

import matplotlib.pyplot as plt
import numpy as np

RANDOM_SEED = 42  # fixed for reproducible demo output / output.png


# --- Weather Model ---
class WeatherGrid:
    def __init__(self, rows, cols):
        self.rows, self.cols = rows, cols
        self.wind_u = np.zeros((rows, cols))
        self.wind_v = np.zeros((rows, cols))
        self.turbulence = np.zeros((rows, cols))

    def generate_test_weather(self):
        """Create a synthetic wind vector field plus a turbulence hotspot."""
        for i in range(self.rows):
            for j in range(self.cols):
                # Wind blows stronger to the left in upper rows.
                self.wind_u[i, j] = -0.5 * (self.rows - i)
                self.wind_v[i, j] = 0.1 * (j - self.cols / 2)
                # Turbulence highest near a fixed hotspot.
                self.turbulence[i, j] = math.exp(-((i - 5) ** 2 + (j - 5) ** 2) / 10)

    def calculate_wind_penalty(self, i, j, di, dj):
        """Extra cost from headwind and turbulence at cell (i, j) when
        moving in direction (di, dj)."""
        u, v = self.wind_u[i, j], self.wind_v[i, j]
        mag = math.hypot(di, dj) + 1e-6
        heading_x, heading_y = di / mag, dj / mag
        # Positive when wind opposes the direction of travel (headwind);
        # negative when the wind pushes the airship along its heading (tailwind).
        headwind_component = -(u * heading_x + v * heading_y)
        return 0.3 * headwind_component + 5 * self.turbulence[i, j]


# --- Cell for A* ---
class Cell:
    def __init__(self):
        self.parent_i = 0
        self.parent_j = 0
        self.g = float("inf")
        self.h = 0
        self.f = float("inf")


# --- A* with Weather ---
def a_star_search(grid, src, dest, weather=None):
    directions = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    rows, cols = len(grid), len(grid[0])
    cells = [[Cell() for _ in range(cols)] for _ in range(rows)]
    si, sj = src
    cells[si][sj].g = 0
    cells[si][sj].h = math.hypot(dest[0] - si, dest[1] - sj)
    cells[si][sj].f = cells[si][sj].h
    open_list = [(cells[si][sj].f, si, sj)]
    closed = [[False] * cols for _ in range(rows)]

    while open_list:
        _, i, j = heapq.heappop(open_list)
        if closed[i][j]:
            continue
        closed[i][j] = True
        if (i, j) == dest:
            return reconstruct_path(cells, dest)
        for di, dj in directions:
            ni, nj = i + di, j + dj
            if not (0 <= ni < rows and 0 <= nj < cols) or closed[ni][nj]:
                continue
            base_cost = math.hypot(di, dj)
            weather_cost = weather.calculate_wind_penalty(i, j, di, dj) if weather else 0
            g_new = cells[i][j].g + base_cost + weather_cost
            h_new = math.hypot(dest[0] - ni, dest[1] - nj)
            f_new = g_new + h_new
            if f_new < cells[ni][nj].f:
                cells[ni][nj].f = f_new
                cells[ni][nj].g = g_new
                cells[ni][nj].h = h_new
                cells[ni][nj].parent_i = i
                cells[ni][nj].parent_j = j
                heapq.heappush(open_list, (f_new, ni, nj))
    return []


def reconstruct_path(cells, dest):
    path = []
    i, j = dest
    while not (cells[i][j].parent_i == i and cells[i][j].parent_j == j):
        path.append((i, j))
        i, j = cells[i][j].parent_i, cells[i][j].parent_j
    path.append((i, j))
    path.reverse()
    return path


# --- Demo Run ---
def main():
    np.random.seed(RANDOM_SEED)

    rows, cols = 10, 10
    grid = [[1] * cols for _ in range(rows)]
    src, dest = (0, 0), (9, 9)

    weather = WeatherGrid(rows, cols)
    weather.generate_test_weather()

    path = a_star_search(grid, src, dest, weather)
    print("Path:", path)

    plt.figure(figsize=(8, 8))
    plt.title("V3: Physics-Based Vector Wind A*")
    x_mesh, y_mesh = np.meshgrid(range(cols), range(rows))
    plt.quiver(x_mesh, y_mesh, weather.wind_u, -weather.wind_v, color="gray", alpha=0.6)
    plt.imshow(weather.turbulence, cmap="Reds", origin="upper", alpha=0.5)

    if path:
        xs, ys = zip(*path)
        plt.plot(ys, xs, "b-o", label="Planned Path")
    plt.plot(src[1], src[0], "go", markersize=12, label="Start")
    plt.plot(dest[1], dest[0], "ro", markersize=12, label="Goal")
    plt.gca().invert_yaxis()
    plt.legend()
    plt.grid(True)
    plt.savefig("output.png", dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()
