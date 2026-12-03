# SPART Weather & Path Planning

Weather data pipelines, wind forecasting and weather-aware A* route planning for a long-endurance **solar airship**, built for the Weather and Path Planning (WnPP) subsystem of SPART, the Solar Airship Research Team at IIT Bombay.

Shreyansh Tripathi · Jul 2025 – Oct 2026

## What's here

| Folder | Contents |
| --- | --- |
| [`Obstacle Avoidance/`](Obstacle%20Avoidance/) | Three generations of weather-aware A* planners (random weather → structured field → wind vectors), with methodology notes |
| [`weather-data/wind/`](weather-data/wind/) | Open-Meteo and ERA5 wind ingestion, SARIMA forecasts, a PyTorch LSTM forecaster |
| [`weather-data/cloud/`](weather-data/cloud/) | ERA5 cloud-cover maps, vertical profiles, animations and a layered cloud radiative-transfer model |
| [`weather-data/solar/`](weather-data/solar/) | ERA5 net surface solar radiation: diurnal means, point time series, sine fits, animation |
| [`validation/`](validation/) | Independent checks of the planners: heuristic admissibility, negative edges, seed sweeps |

## Route planning

All three planners search an 8-connected grid with A*.

| | V1: random weather | V2: structured field | V3: vector wind |
| --- | --- | --- | --- |
| Weather | Random per-cell wind, turbulence, storms | Smooth wind gradient + Gaussian turbulence hotspot | Full (u, v) wind vector field |
| Cost | Distance + weather + energy + turn penalty | Distance + weather + turn penalty | Distance + headwind/tailwind (dot product) + turbulence |
| Airship inertia | Heading tracked, turn penalty | Heading tracked, turn penalty | – |

![V3 vector-wind planner](Obstacle%20Avoidance/src/version_3_vector_wind/output.png)

**Validation** ([`validation/planner_checks.py`](validation/planner_checks.py), results in `planner_checks.json`): the true cost-to-go is computed by reverse Dijkstra and compared with each planner's heuristic and result.

| Check | V1 | V2 | V3 |
| --- | --- | --- | --- |
| Path cost vs. true optimum (seed 42) | 184.72 vs 182.61 (**within 1.2%**) | 65.84 = optimum | 31.29 = Bellman-Ford optimum |
| Heuristic admissible at seed 42 | yes (7,192 states) | yes (7,192 states) | yes (99 cells) |
| Heuristic admissible over seeds 0–99 | **100 / 100** | 63 / 100 (max overestimate 1.67) | – |
| Negative step costs | 0 | 0 | 4 of 684 (tailwinds) |

Tailwinds make V3's edge costs negative, where A* with a closed set is not guaranteed to be optimal, so its result is checked against Bellman-Ford, which handles negative edges.

```bash
pip install -r "Obstacle Avoidance/requirements.txt"
python "Obstacle Avoidance/src/version_3_vector_wind/vector_wind_astar.py"
python validation/planner_checks.py
```

## Weather data

**Wind.** `fetch_open_meteo_2023_2024.py` pulls 17,544 hourly 100 m wind speed / direction values (2023–2024) from the Open-Meteo archive API. The SARIMA scripts (statsmodels, (1,0,0)(1,0,0)₇ daily and (1,0,0)(1,0,0)₂₄ hourly) produce 31-day and 1-year forecasts. `lstm_era5_wind_forecast.py` reads ERA5 u100 / v100 GRIB data with xarray + cfgrib, z-scores it and trains a 2-layer PyTorch LSTM (hidden size 64) with a **168-hour look-back** and a **168-hour autoregressive horizon** (8,448 training windows for a year of hourly data).

**Cloud and radiation.** ERA5 fractional cloud cover on 16 pressure levels (1000–500 hPa) is mapped, averaged and animated. `cloud_radiation_transfer.py` converts pressure to height with the hypsometric equation (scale height ≈ 7.9 km at 270 K), interpolates cloud fraction onto 200 height levels and attenuates sunlight through low, middle and high cloud layers with layer-specific extinction and single-scattering albedo.

**Solar.** ERA5 net surface solar radiation (hourly accumulations, J/m²) is de-accumulated, converted to W/m² and analysed along the route: a 30-day diurnal composite, point time series, a 24-hour sine fit and an animated map (peak ≈ 640 W/m²).

The ERA5 GRIB files (South Atlantic, 0.25°, up to ~2 GB each) come from the [Copernicus Climate Data Store](https://cds.climate.copernicus.eu) and are not included; each script names the file it expects at the top.

## Known limitations

- The SARIMA models have no constant term, so long forecasts decay toward zero instead of the series mean, and wind direction is modelled as a linear variable without handling the 0°/360° wrap.
- The weather pipelines are not yet wired into the planners, which still use synthetic fields.
- These were research scripts written as the team's needs evolved; they are kept close to their original form.

## References

- Hersbach et al. (2020). *The ERA5 global reanalysis.* Quarterly Journal of the Royal Meteorological Society 146(730).
- Hart, Nilsson & Raphael (1968). *A formal basis for the heuristic determination of minimum cost paths.* IEEE Trans. SSC 4(2).
