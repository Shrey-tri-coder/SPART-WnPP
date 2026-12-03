import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt

# ---- STEP 1: Load GRIB file ----
ds = xr.open_dataset(
    "netsolarsurface_dec_2025.grib",
    engine="cfgrib"
)

# ---- STEP 2: Extract variable ----
solar = ds['ssr']   # change if your variable name is different

# ---- STEP 3: Select location ----
solar = solar.sel(latitude=-20, longitude=0, method="nearest")

# ---- STEP 4: Convert to DataFrame (flatten time + step) ----
df = solar.to_dataframe().reset_index()

# ---- STEP 5: Create actual timeline ----
df["valid_time"] = df["time"] + df["step"]

# ---- STEP 6: Clean and sort ----
df = df.sort_values("valid_time")
df = df.drop_duplicates(subset="valid_time")

# ---- STEP 7: Convert to time series ----
solar_series = df.set_index("valid_time")["ssr"]

# ---- STEP 8: Convert accumulated → per-step values ----
solar_series = solar_series.diff()

# ---- STEP 9: Handle missing values ----
solar_series = solar_series.interpolate()

# ---- STEP 10: Plot ----
plt.figure()
solar_series.plot()

plt.title("Net Solar Radiation at (lat=-20, lon=0)")
plt.xlabel("Time")
plt.ylabel("Radiation")
plt.grid()

plt.show()
