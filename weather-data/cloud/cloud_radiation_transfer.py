import numpy as np
import xarray as xr
from scipy.interpolate import interp1d

# -------------------------------
# USER SETTINGS
# -------------------------------
grib_file = "fractionalcloudcover_dec_2025.grib"
time_index = 12
Zc = 10000.0

# -------------------------------
# LOAD DATA
# -------------------------------
ds = xr.open_dataset(grib_file, engine="cfgrib")
cc = ds["cc"]

cc_t = cc.isel(time=time_index)

C_3d = cc_t.values              # (levels, lat, lon)
lats = cc_t.latitude.values
lons = cc_t.longitude.values

p_hPa = cc_t.isobaricInhPa.values
p = p_hPa * 100

# -------------------------------
# PRESSURE → HEIGHT
# -------------------------------
R = 287
g = 9.81
T_mean = 270

z_levels = (R*T_mean/g) * np.log(p[0] / p)

# sort vertical axis
idx = np.argsort(z_levels)
z_levels = z_levels[idx]
C_3d = C_3d[idx,:,:]

# restrict to cloud top
mask = z_levels <= Zc
z_levels = z_levels[mask]
C_3d = C_3d[mask,:,:]

# -------------------------------
# UNIFORM HEIGHT GRID
# -------------------------------
z_grid = np.linspace(0, Zc, 200)
dz = z_grid[1] - z_grid[0]

interp_func = interp1d(
    z_levels,
    C_3d,
    axis=0,
    bounds_error=False,
    fill_value=0.0
)

Cz = interp_func(z_grid)        # (Nz, lat, lon)

# -------------------------------
# RADIATIVE CONSTANTS
# -------------------------------
kappa_L = 3e-3
kappa_M = 1.5e-3
kappa_I = 3e-4

omega_L = 0.998
omega_M = 0.993
omega_I = 0.97

F0 = 1.0

# layer parameters vs height
kappa_vec = np.where(
    z_grid < 4000, kappa_L,
    np.where(z_grid < 6000, kappa_M, kappa_I)
)

omega_vec = np.where(
    z_grid < 4000, omega_L,
    np.where(z_grid < 6000, omega_M, omega_I)
)

# reshape for broadcasting
kappa_3d = kappa_vec[:,None,None]
omega_3d = omega_vec[:,None,None]

# -------------------------------
# OPTICAL DEPTH τ(z)
# -------------------------------
extinction = Cz * kappa_3d

tau_down = np.cumsum(extinction[::-1,:,:], axis=0)[::-1,:,:] * dz
tau0 = tau_down[0,:,:]

# -------------------------------
# DIRECT TRANSMISSION
# -------------------------------
direct_term = np.exp(-tau0)

# -------------------------------
# SCATTERING CONTRIBUTION
# -------------------------------
scattering = omega_3d * extinction * np.exp(-tau_down)
scatter_int = np.sum(scattering, axis=0) * dz

# -------------------------------
# TOTAL DOWNWARD FLUX
# -------------------------------
F_down = F0 * (direct_term + scatter_int)

# -------------------------------
# OUTPUT
# -------------------------------
print("F_down shape:", F_down.shape)
print("Min flux:", np.min(F_down))
print("Max flux:", np.max(F_down))
print("Mean flux:", np.mean(F_down))
