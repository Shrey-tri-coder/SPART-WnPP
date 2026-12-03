import xarray as xr
import numpy as np

# ---- STEP 1: Load GRIB ----
ds = xr.open_dataset("netsolarsurface_dec_2025.grib", engine="cfgrib")

# ---- STEP 2: Extract SSR ----
ssr = ds['ssr']  # (time, step, lat, lon)

# ---- STEP 3: Remove singleton dims ----
ssr = ssr.squeeze()

# ---- STEP 4: Convert to numpy ----
ssr_np = ssr.values  # (63, 12, Ny, Nx)

# ---- STEP 5: Flatten time + step ----
T, S, Ny, Nx = ssr_np.shape
ssr_np = ssr_np.reshape(T * S, Ny, Nx)  # (756, Ny, Nx)

# ---- STEP 6: Keep 30 days ----
ssr_np = ssr_np[:720]

# ---- STEP 7: Convert to solar flux (W/m²) ----
flux = ssr_np / 3600.0

# ---- STEP 8: Reshape into (days, hours, lat, lon) ----
flux_reshaped = flux.reshape(30, 24, Ny, Nx)

# ---- STEP 9: Average over days ----
flux_avg = np.mean(flux_reshaped, axis=0)  # (24, Ny, Nx)

# ---- FINAL OUTPUT ----
print("Final shape:", flux_avg.shape)
import matplotlib.pyplot as plt

T = 3 # hour
lats = ds['latitude'].values
lons = ds['longitude'].values
plt.figure(figsize=(10, 6))

plt.pcolormesh(lons, lats, flux_avg[T], shading='auto')

plt.colorbar(label='Solar Radiance (W/m²)')
plt.title(f"Solar Radiance at Hour {T}")
plt.xlabel("Longitude")
plt.ylabel("Latitude")

plt.show()
# flux_avg[hour, i, j] → avg solar radiance (W/m²)
