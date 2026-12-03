import xarray as xr
import numpy as np
import matplotlib.pyplot as plt

# Load dataset
ds = xr.open_dataset(
    "fractionalcloudcover_dec_2025.grib",
    engine="cfgrib"
)

cloud = ds["cc"]

# Define region
lat_min, lat_max = -40, 0
lon_min, lon_max = -40, 25

# Select region
cloud_region = cloud.sel(
    latitude=slice(lat_max, lat_min),
    longitude=slice(lon_min, lon_max)
)

# ---- Vertical average over pressure levels ----
pressure = cloud_region["isobaricInhPa"]
weights = pressure / pressure.sum()

cloud_vert_mean = cloud_region.weighted(weights).mean(dim="isobaricInhPa")

# ---- Pick a RANDOM day ----
unique_days = np.unique(cloud_vert_mean["time"].dt.date.values)
random_day = np.random.choice(unique_days)

cloud_one_day = cloud_vert_mean.sel(time=str(random_day))

print(f"Randomly selected day: {random_day}")
print(cloud_one_day)
