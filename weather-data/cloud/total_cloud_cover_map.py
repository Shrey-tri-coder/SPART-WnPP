import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# -------- 1. Load GRIB file (Total Cloud Cover is vertically integrated) --------
ds = xr.open_dataset(
    "your_file.grib",
    engine="cfgrib",
    backend_kwargs={
        "filter_by_keys": {
            "typeOfLevel": "entireAtmosphere"  # or "surface" (depends on dataset)
        }
    }
)

# -------- 2. Extract Total Cloud Cover variable --------
# Common names: "tcc", "tcdc"
tcc = ds["tcc"]

# Optional: convert to percentage if in fraction
if tcc.max() <= 1.0:
    tcc = tcc * 100.0
    units = "%"
else:
    units = "%"

# -------- 3. Plot TOTAL vertical cloud cover map (lat–lon) --------
fig = plt.figure(figsize=(12, 6))
ax = plt.axes(projection=ccrs.PlateCarree())

tcc.plot(
    ax=ax,
    transform=ccrs.PlateCarree(),
    cmap="Greys",
    cbar_kwargs={"label": f"Total Cloud Cover ({units}, vertically integrated)"}
)

ax.coastlines()
ax.add_feature(cfeature.BORDERS, linewidth=0.5)
ax.set_title("Total Cloud Cover (Entire Atmospheric Column)")
plt.show()
