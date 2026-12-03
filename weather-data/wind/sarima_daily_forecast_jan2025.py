# -----------------------------
# predict_jan2025.py
# -----------------------------
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
import twoyearsapi  # the module above

# -----------------------------
# 1. Fetch 2023 + 2024 data
# -----------------------------
df = twoyearsapi.get_hourly_data_2023_2024()
print(f"Original data shape: {df.shape}")

df['date'] = pd.to_datetime(df['date'])
df.set_index('date', inplace=True)

# -----------------------------
# 2. Resample daily
# -----------------------------
df_daily = df.resample('D').mean().ffill()
print(f"Daily data shape: {df_daily.shape}")

# -----------------------------
# 3. Fit SARIMA models
# -----------------------------
# Weekly seasonality for daily data
seasonal_order = (1,0,0,7)

model_speed = SARIMAX(df_daily['wind_speed_100m'], order=(1,0,0), seasonal_order=seasonal_order)
fit_speed = model_speed.fit(disp=False)

model_dir = SARIMAX(df_daily['wind_direction_100m'], order=(1,0,0), seasonal_order=seasonal_order)
fit_dir = model_dir.fit(disp=False)

# -----------------------------
# 4. Forecast January 2025 (31 days)
# -----------------------------
forecast_days = 31
dates_jan2025 = pd.date_range(start='2025-01-01', periods=forecast_days, freq='D')

speed_forecast = fit_speed.get_forecast(steps=forecast_days).predicted_mean
dir_forecast = fit_dir.get_forecast(steps=forecast_days).predicted_mean

speed_forecast.index = dates_jan2025
dir_forecast.index = dates_jan2025

# -----------------------------
# 5. Plot last 30 days of 2024 + Jan 2025 forecast
# -----------------------------
plt.figure(figsize=(14,6))
plt.plot(df_daily['wind_speed_100m'][-30:], label='Wind Speed (last 30 days of 2024)')
plt.plot(df_daily['wind_direction_100m'][-30:], label='Wind Direction (last 30 days of 2024)')
plt.plot(speed_forecast, '--', label='Forecast Wind Speed (Jan 2025)')
plt.plot(dir_forecast, '--', label='Forecast Wind Direction (Jan 2025)')

plt.xlabel("Date")
plt.ylabel("Wind (m/s / degrees)")
plt.title("Wind Forecast: Last 30 days of 2024 + January 2025")
plt.legend()
plt.grid(True)
plt.show()

# -----------------------------
# 6. Save forecast to CSV
# -----------------------------
forecast_df = pd.DataFrame({
    'wind_speed_100m': speed_forecast,
    'wind_direction_100m': dir_forecast
})
forecast_df.to_csv("wind_forecast_jan2025.csv", index_label="date")
print("January 2025 wind forecast saved to 'wind_forecast_jan2025.csv'")
