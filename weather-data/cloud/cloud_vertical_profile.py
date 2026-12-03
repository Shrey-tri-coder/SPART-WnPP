import xarray as xr
import numpy as np
import matplotlib.pyplot as plt

# Load dataset
ds = xr.open_dataset(
    "fractionalcloudcover_dec_2025.grib",
    engine="cfgrib"
)

# Select cloud cover
cc = ds["cc"]

# Compute horizontal mean at all pressure levels
cc_profile = (
    cc
    .isel(time=0)  # select one time
    .mean(dim=("latitude", "longitude"))
)

# Extract pressure and cloud values
pressure = cc_profile.isobaricInhPa.values
cloud_mean = cc_profile.values

# Plot
plt.figure()
plt.plot(cloud_mean, pressure, marker="o")
plt.gca().invert_yaxis()   # pressure decreases with height
plt.xlabel("Mean cloud fraction")
plt.ylabel("Pressure (hPa)")
plt.title("Horizontally averaged cloud cover vs pressure")
plt.grid(True)
plt.show()
