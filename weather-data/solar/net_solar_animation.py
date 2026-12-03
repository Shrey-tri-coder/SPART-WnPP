import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from matplotlib.animation import FuncAnimation, PillowWriter

# Load dataset
ds = xr.open_dataset("netsolarsurface_dec_2025.grib", engine="cfgrib")

# Extract variable
var = ds['ssr']

# Create real_time = time + step
ds2 = var.assign_coords(
    real_time=ds['time'] + ds['step']
)

# Stack into 1D time axis
ds2 = ds2.stack(real_time=("time", "step"))

# Sort time (important)
ds2 = ds2.sortby("real_time")

# Convert accumulated → hourly difference
ds2 = ds2.diff(dim="real_time")

# Reduce frames (for smoother + smaller GIF)
ds2 = ds2.isel(real_time=slice(0, None, 3))

# ------------------ PLOTTING ------------------

fig = plt.figure(figsize=(8, 5))
ax = plt.axes(projection=ccrs.PlateCarree())

# Initial frame
data = ds2.isel(real_time=0)

mesh = ax.pcolormesh(
    ds.longitude,
    ds.latitude,
    data,
    cmap='inferno',
    vmin=0,
    vmax=1e6,   # adjust if needed
    transform=ccrs.PlateCarree()
)

ax.coastlines()
cbar = plt.colorbar(mesh, ax=ax, label='Surface Solar Radiation (J/m² per hour)')

title = ax.set_title(f"Time: {str(ds2.real_time[0].values)}")

# ------------------ ANIMATION ------------------

def update(frame):
    data = ds2.isel(real_time=frame)

    mesh.set_array(data.values.ravel())
    title.set_text(f"Time: {str(ds2.real_time[frame].values)}")

    return mesh, title

ani = FuncAnimation(
    fig,
    update,
    frames=len(ds2.real_time),
    interval=200
)

# Save as GIF
ani.save("ssr_animation.gif", writer=PillowWriter(fps=5))

plt.show()
