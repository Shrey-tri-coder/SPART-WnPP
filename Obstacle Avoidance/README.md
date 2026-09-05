# Weather-Aware Path Planning for Solar Airships

Evolution of A*-based trajectory planning for autonomous solar airships
under varying atmospheric conditions — from stochastic weather
environments to physics-based wind-field navigation.

Each version below is a self-contained script exploring a different
modeling trade-off between **atmospheric realism** and **vehicle
dynamics realism**. Together they show a progression rather than three
unrelated experiments.

## Versions

### Version 1 — Random Weather A*
`src/version_1_random_weather/random_weather_astar.py`

- Per-cell randomized wind, turbulence, and storm probability
- Heading-aware search state (airship orientation tracked at each node)
- Turn penalty to approximate airship inertia
- Simple colored-cell visualization of storms/turbulence/headwind zones

### Version 2 — Structured Weather Field A*
`src/version_2_structured_weather/weather_field_astar.py`

- Continuous, spatially-correlated wind gradient (not random per cell)
- Gaussian turbulence hotspot instead of random noise
- Object-oriented split between `GridEnvironment`, `AStarPlanner`, and
  visualization — closer to a simulation framework than a single script
- Heading + turn-penalty constraint carried over from V1
- Heatmap + numbered waypoint visualization

### Version 3 — Vector Wind Model A*
`src/version_3_vector_wind/vector_wind_astar.py`

- Wind represented as a full velocity vector field (`wind_u`, `wind_v`),
  not a scalar magnitude
- Explicit headwind/tailwind cost term based on the dot product between
  travel direction and local wind vector
- Quiver-plot visualization of the wind field alongside the planned path
- Trades away heading/turn-rate constraints in exchange for more
  realistic wind physics

## Comparison

| Aspect | V1: Random Weather | V2: Structured Field | V3: Vector Wind |
|---|---|---|---|
| Weather model | Random per-cell | Continuous synthetic field | Wind vector field |
| Wind representation | Scalar | Scalar gradient | Vector (u, v) |
| Turbulence | Uniform random | Gaussian hotspot | Gaussian hotspot |
| Airship heading tracked | Yes | Yes | No |
| Turn penalty | Yes | Yes | No |
| Obstacles / storms | Random storm cells | Random obstacles | None |
| Visualization | Colored cells | Heatmaps + waypoints | Wind vectors + turbulence |
| Code structure | Single script | Planner/environment split | Compact research prototype |

See `docs/methodology.md` for a fuller discussion of what each version
gets right, where it falls short, and how a production planner would
combine them.

## Running

```bash
pip install -r requirements.txt
python src/version_1_random_weather/random_weather_astar.py
python src/version_2_structured_weather/weather_field_astar.py
python src/version_3_vector_wind/vector_wind_astar.py
```

Each script is seeded (`RANDOM_SEED = 42`) so the generated `output.png`
matches what's committed in this repo.

## Suggested next step

A production-grade planner for a real solar airship would combine:

- V2's environment/planner architecture
- V3's directional wind-vector cost model
- V1's heading state and turn-rate constraint

with state `(row, col, heading)` and a cost function of
`distance + wind-vector effect + turbulence + turn penalty + energy consumption`,
ideally driven by real forecast data (e.g. ERA5 wind fields) rather than
synthetic fields, and using an anytime/replanning algorithm such as
D* Lite for in-flight weather updates.
