import xarray as xr
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
import matplotlib.pyplot as plt
import random

# =====================================
# CONFIG
# =====================================
DATA_FILE = "data_2024_u,v_100m.grib"  # change if your filename differs
FORECAST_HOURS = 168  # 7 days
EPOCHS = 10
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =====================================
# MODEL
# =====================================
class WindForecast1D(nn.Module):
    def __init__(self, input_size=2, hidden_size=64, num_layers=2, output_size=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x, future_steps=168):
        outputs = []
        h, c = None, None
        out, (h, c) = self.lstm(x)
        inp = x[:, -1:, :]
        for _ in range(future_steps):
            out, (h, c) = self.lstm(inp, (h, c))
            pred = self.fc(out)
            outputs.append(pred)
            inp = pred
        return torch.cat(outputs, dim=1)  # (B, future_steps, 2)

# =====================================
# RANDOM COORDINATE SELECTION
# =====================================
def get_random_coordinate(ds):
    lats = ds.latitude.values
    lons = ds.longitude.values
    rand_lat = random.uniform(lats.min(), lats.max())
    rand_lon = random.uniform(lons.min(), lons.max())
    return rand_lat, rand_lon

# =====================================
# NEAREST GRID POINT
# =====================================
def get_nearest_indices(ds, lat, lon):
    lat_idx = np.abs(ds.latitude.values - lat).argmin()
    lon_idx = np.abs(ds.longitude.values - lon).argmin()
    return lat_idx, lon_idx

# =====================================
# MAIN PREDICTION FUNCTION
# =====================================
def predict_location(ds):
    try:
        lat_in = input("Enter latitude (or press Enter for random): ").strip()
        lon_in = input("Enter longitude (or press Enter for random): ").strip()
        if lat_in == "" or lon_in == "":
            lat_in, lon_in = get_random_coordinate(ds)
            print(f"No coordinate entered — using random point inside dataset: ({lat_in:.2f}, {lon_in:.2f})")
        else:
            lat_in = float(lat_in)
            lon_in = float(lon_in)
            print(f"Using manual coordinate: ({lat_in}, {lon_in})")
    except Exception as e:
        print(f"⚠️ Invalid input, picking random coordinate. Error: {e}")
        lat_in, lon_in = get_random_coordinate(ds)
        print(f"Using random point: ({lat_in:.2f}, {lon_in:.2f})")

    lat_idx, lon_idx = get_nearest_indices(ds, lat_in, lon_in)
    print(f"Nearest grid point to ({lat_in:.2f}, {lon_in:.2f}) is at index ({lat_idx}, {lon_idx})")

    # Extract u and v
    u_pt = ds["u100"][:, lat_idx, lon_idx].values
    v_pt = ds["v100"][:, lat_idx, lon_idx].values
    series = np.stack([u_pt, v_pt], axis=1)  # (T, 2)

    # Normalize
    mean = np.mean(series, axis=0)
    std = np.std(series, axis=0)
    series = (series - mean) / (std + 1e-6)

    # Prepare training data
    lookback = 168  # 1 week lookback
    X, Y = [], []
    for i in range(len(series) - lookback - FORECAST_HOURS):
        X.append(series[i:i+lookback])
        Y.append(series[i+lookback:i+lookback+FORECAST_HOURS])
    X = np.array(X)
    Y = np.array(Y)

    X_t = torch.tensor(X, dtype=torch.float32)
    Y_t = torch.tensor(Y, dtype=torch.float32)

    model = WindForecast1D().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    print("Training short model for demonstration...")
    for ep in range(EPOCHS):
        model.train()
        pbar = tqdm(range(len(X_t)), desc=f"Epoch {ep+1}")
        total_loss = 0
        for i in pbar:
            xb = X_t[i:i+1].to(DEVICE)
            yb = Y_t[i:i+1].to(DEVICE)
            pred = model(xb, future_steps=FORECAST_HOURS)
            loss = loss_fn(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
            pbar.set_postfix({"loss": total_loss / (i+1)})

    # Forecast on last segment
    model.eval()
    with torch.no_grad():
        x_in = torch.tensor(series[-lookback:], dtype=torch.float32).unsqueeze(0).to(DEVICE)
        pred = model(x_in, future_steps=FORECAST_HOURS).cpu().numpy()[0]
        pred = pred * (std + 1e-6) + mean  # denormalize

    # Plot forecast
    plt.figure(figsize=(10,5))
    plt.plot(pred[:,0], label="u forecast", color="blue")
    plt.plot(pred[:,1], label="v forecast", color="red")
    plt.title(f"7-day Wind Forecast at ({lat_in:.2f}, {lon_in:.2f})")
    plt.xlabel("Hours ahead")
    plt.ylabel("Wind velocity (m/s)")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

# =====================================
# MAIN
# =====================================
if __name__ == "__main__":
    print("Loading dataset...")
    ds = xr.open_dataset(DATA_FILE, engine="cfgrib")
    print(f"Dataset vars: {list(ds.data_vars)}")
    predict_location(ds)
