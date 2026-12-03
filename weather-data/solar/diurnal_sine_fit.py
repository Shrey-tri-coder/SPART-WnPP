import xarray as xr
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# =========================
# 1. LOAD GRIB FILE
# =========================
file_path = "netsolarsurface.grib"   # <-- change this

ds = xr.open_dataset(file_path, engine="cfgrib")
print(ds)

# =========================
# 2. SELECT VARIABLE
# =========================
# Change this if needed after seeing ds
var_name = list(ds.data_vars)[0]
data = ds[var_name]

print("Using variable:", var_name)

# =========================
# 3. SELECT LOCATION
# =========================
lat, lon = -20, 0  # Mumbai example

point = data.sel(latitude=lat, longitude=lon, method="nearest")

# =========================
# 4. CONVERT TO TIMESERIES
# =========================
df = point.to_dataframe().reset_index()

# Keep only time + value
df = df[['time', var_name]]
df.rename(columns={var_name: 'value'}, inplace=True)

df['time'] = pd.to_datetime(df['time'])
df.set_index('time', inplace=True)

# Resample hourly (important)
df = df.resample('1h').mean().interpolate()
df = df.iloc[:24*7]
df['value'] = df['value'].rolling(5, center=True).mean()

# Remove NaN values created by rolling
df = df.dropna()

print(df.head())

# =========================
# 5. CLEAN (solar-specific)
# =========================
# Remove night values (optional but useful)
#df = df[df['value'] > 0]

# =========================
# 6. FIT PERIODIC MODEL
# =========================
t = np.arange(len(df))
y = df['value'].values

def model(t, A, phi, C):
    omega = 2 * np.pi / 24
    return A * np.sin(omega * t + phi) + C

# Initial guess helps a lot
guess = [np.max(y), 0, np.mean(y)]

params, _ = curve_fit(model, t, y, p0=guess, maxfev=10000)

A, phi, C = params
print(f"A={A}, phi={phi}, C={C}")

# =========================
# 7. PREDICTION
# =========================
y_pred = model(t, A, phi, C)

# =========================
# 8. PLOT
# =========================
plt.figure(figsize=(10,5))
plt.plot(df.index, y, label="Actual")
plt.plot(df.index, y_pred, '--', label="Periodic Fit")
plt.legend()
plt.title("Periodic Model Fit")
plt.show()
