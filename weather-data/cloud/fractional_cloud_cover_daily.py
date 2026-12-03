import xarray as xr
import matplotlib.pyplot as plt

ds = xr.open_dataset(
    "fractionalcloudcover_dec_2025.grib",
    engine="cfgrib"
)

cloud = ds["cc"]   # change if variable name is different

lat_min, lat_max = -40, 0    
lon_min, lon_max = -40, 25  

# Select the region
region_tcc = cloud.sel(
    latitude=slice(lat_max, lat_min),   # descending order
    longitude=slice(lon_min, lon_max)
)


region_mean = region_tcc.mean(dim=["latitude", "longitude"]).resample(time="1D").mean()

plt.figure(figsize=(12,5))
plt.plot(region_mean['time'], region_mean, marker='o', linestyle='-')
plt.title("Daily Mean Cloud Fraction over Region (0N-40S, 40W-25E)")
plt.ylabel("Cloud Fraction (0-1)")
plt.xlabel("Date")
plt.grid(True)
plt.show()
