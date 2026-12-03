import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# Load dataset
ds = xr.open_dataset(
    "fractionalcloudcover_dec_2025.grib",
    engine="cfgrib"
)

cc = ds["cc"]

# Set up figure
fig, ax = plt.subplots(figsize=(8, 5))

# Initial frame
cc0 = cc.isel(time=0).max(dim="isobaricInhPa")

mesh = ax.pcolormesh(
    cc0.longitude,
    cc0.latitude,
    cc0,
    shading="auto",
    vmin=0,
    vmax=1
)

cbar = plt.colorbar(mesh, ax=ax)
cbar.set_label("Maximum cloud fraction")

ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")

# Update function
def update(frame):
    cc_frame = cc.isel(time=frame).max(dim="isobaricInhPa")
    mesh.set_array(cc_frame.values.ravel())
    ax.set_title(f"Max cloud cover | Time: {ds.time.values[frame]}")
    return mesh,

# Create animation
ani = animation.FuncAnimation(
    fig,
    update,
    frames=len(ds.time),
    interval=500
)

# Use explicit FFMpegWriter
writer = animation.FFMpegWriter(
    fps=2,
    metadata=dict(artist="Cloud Analysis"),
    bitrate=1800
)

ani.save("max_cloud_cover_hourly.mp4", writer=writer, dpi=150)

plt.close()
