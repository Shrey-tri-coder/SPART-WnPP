import xarray as xr
import matplotlib.pyplot as plt

# Load dataset
ds = xr.open_dataset("2025week1.grib", engine="cfgrib")

# Variables
u = ds['u100']
v = ds['v100']

# Target coordinates
lat, lon = -19.75, -13.09

# Select nearest grid point
u_point = u.sel(latitude=lat, longitude=lon, method='nearest')
v_point = v.sel(latitude=lat, longitude=lon, method='nearest')

# Plot both u and v in same figure
plt.figure(figsize=(10, 6))
plt.plot(u_point['time'], u_point, label='U100 (eastward wind)', linewidth=2)
plt.plot(v_point['time'], v_point, label='V100 (northward wind)', linewidth=2)

plt.title(f"Wind Components at ({float(u_point.latitude.values):.2f}, {float(u_point.longitude.values):.2f})", fontsize=13)
plt.xlabel("Time")
plt.ylabel("Wind Velocity (m/s)")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()
