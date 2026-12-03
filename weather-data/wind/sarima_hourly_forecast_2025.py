# -----------------------------
# predict_2025_from_api.py
# -----------------------------
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
import twoyearsapi  # your module that returns historical Open-Meteo data

# -----------------------------
# 1. Extract historical data from 2yearsapi.py
# -----------------------------
# Assume 2yearsapi has a function: get_hourly_data() returning a DataFrame
# with columns: 'date', 'wind_speed_100m', 'wind_direction_100m'
df = twoyearsapi.get_hourly_data()  
df['date'] = pd.to_datetime(df['date'])
df.set_index('date', inplace=True)

# -----------------------------
# 2. Fit SARIMA models
# -----------------------------
seasonal_order = (1, 0, 0, 24)  # daily seasonality for hourly data

model_speed = SARIMAX(df['wind_speed_100m'], order=(1,0,0), seasonal_order=seasonal_order)
fit_speed = model_speed.fit(disp=False)

model_dir = SARIMAX(df['wind_direction_100m'], order=(1,0,0), seasonal_order=seasonal_order)
fit_dir = model_dir.fit(disp=False)

# -----------------------------
# 3. Forecast 2025 (hourly)
# -----------------------------
forecast_hours = 365 * 24
speed_forecast = fit_speed.get_forecast(steps=forecast_hours).predicted_mean
dir_forecast = fit_dir.get_forecast(steps=forecast_hours).predicted_mean

dates_2025 = pd.date_range(start='2025-01-01', periods=forecast_hours, freq='H')
speed_forecast.index = dates_2025
dir_forecast.index = dates_2025

# -----------------------------
# 4. Plot last 30 days of 2024 + first 30 days of 2025
# -----------------------------
plt.figure(figsize=(14,6))
plt.plot(df['wind_speed_100m'][-24*30:], label='Wind Speed (last 30 days of 2024)')
plt.plot(df['wind_direction_100m'][-24*30:], label='Wind Direction (last 30 days of 2024)')
plt.plot(speed_forecast[:24*30], '--', label='Forecast Wind Speed (first 30 days of 2025)')
plt.plot(dir_forecast[:24*30], '--', label='Forecast Wind Direction (first 30 days of 2025)')

plt.xlabel("Date")
plt.ylabel("Wind (m/s / degrees)")
plt.title("Wind Forecast: Last 30 days of 2024 + First 30 days of 2025")
plt.legend()
plt.grid(True)
plt.show()

# -----------------------------
# 5. Save full 2025 forecast to CSV
# -----------------------------
forecast_df = pd.DataFrame({
    'wind_speed_100m': speed_forecast,
    'wind_direction_100m': dir_forecast
})
forecast_df.to_csv("wind_forecast_2025.csv", index_label="date")
print("2025 wind forecast saved to 'wind_forecast_2025.csv'")
