# Methodology & Known Limitations

All three versions solve the same core problem — find a minimum-cost
path from a source to a destination cell on a grid using A* search —
but differ in how they model the atmosphere and the vehicle. This
document records the trade-offs and the known limitations of each,
so they're documented rather than discovered by a reader at random.

## Shared algorithm

All three use A* with an 8-connected grid (4 cardinal + 4 diagonal
moves) and a Euclidean-distance heuristic (`math.hypot`) to the goal.

**Search state:**
- V1, V2: `(row, col, heading)` — the same cell reached with a
  different heading is treated as carrying different cost implications
  because of the turn penalty, even though only one `Cell` object per
  grid position is kept (heading is stored as an attribute on that
  cell, overwritten whenever a cheaper path to that position is found).
- V3: `(row, col)` only — heading is not part of the model.

## Fixes applied when consolidating these scripts

1. **Missing closed-set check (V1).** The original V1 script pushed
   neighbors to the heap without a `closed` set, so stale, higher-cost
   heap entries for an already-finalized cell could be popped and
   reprocessed later. V2 and V3 already had this guard; V1 was updated
   to match.
2. **Unnormalized turn angle (V1, V2).** `new_theta - current_theta`
   was used directly, so a heading flip such as -170° → 170° was
   scored as a 340° turn instead of the true 20° turn. Both versions
   now wrap the angle to `(-180°, 180°]` before applying the turn
   penalty.
3. **Ambiguous variable naming.** `dp` was renamed to `energy_weight`
   throughout, and `get_cost` / `get_cell_cost` were renamed to
   `calculate_transition_cost` (or `calculate_wind_penalty` in V3) to
   make the cost function's role clear without reading the
   implementation.
4. **Reproducibility.** Each script now seeds `random`/`numpy.random`
   with a fixed value so the committed `output.png` for each version
   matches what running the script produces.

## Remaining limitations (by design, not oversights)

- **Heuristic admissibility.** The Euclidean-distance heuristic is
  admissible for the pure-distance component of the cost, but once
  weather weights (turbulence, turn penalty, energy weight) become
  large relative to distance, the heuristic can understate the true
  remaining cost in some regions and overstate it in others. In
  practice this means paths returned by all three versions are
  **near-optimal, not provably optimal**, once weather costs dominate.
  A weather-aware heuristic (e.g., a lower bound derived from the
  minimum possible weather cost per cell) would restore a formal
  optimality guarantee.
- **V1 — spatially uncorrelated weather.** Independent random weather
  per cell does not reflect how real atmospheric conditions vary
  smoothly over space. It's useful for stress-testing that storm
  avoidance and turn penalties work, but not for realistic route
  planning.
- **V2 — scalar wind.** The wind gradient is smooth and directionally
  plausible along one axis, but a single scalar per cell can't
  represent wind blowing from an arbitrary direction, so headwind vs.
  tailwind effects relative to the airship's heading aren't modeled.
- **V3 — no vehicle dynamics.** The vector wind model captures
  headwind/tailwind physics correctly, but drops the heading state and
  turn penalty entirely, so the airship can pivot instantaneously
  between grid steps, which is not physically realistic for a
  lighter-than-air vehicle with momentum.

## Recommended direction for a production planner

Combine:

- V2's `GridEnvironment` / `AStarPlanner` separation for maintainability,
- V3's vector wind cost model for physically meaningful headwind/tailwind
  effects,
- V1/V2's heading state and turn-rate constraint for vehicle realism,

into a single planner with state `(row, col, heading)` and cost:

```
cost = distance
     + wind_vector_effect(heading, wind_u, wind_v)
     + turbulence_weight * turbulence
     + turn_weight * turn_angle
     + energy_weight * estimated_energy_use
```

For real deployment, replace the synthetic weather fields with
interpolated forecast data (e.g., ERA5 reanalysis wind fields) and
consider an incremental/replanning search such as D* Lite so the route
can be updated in flight as new forecasts arrive, rather than
replanning from scratch.
