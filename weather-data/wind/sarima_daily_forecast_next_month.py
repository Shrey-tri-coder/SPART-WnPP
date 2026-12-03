import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
import twoyearsapi  # your module fetching 2023+2024 hourly data

# -----------------------------
# 1. Fetch historical hourly data (all of 2023 + 2024)
# -----------------------------
df = twoyearsapi.get_hourly_data_2023_2024()
print(f"Original data shape: {df.shape}")

df['date'] = pd.to_datetime(df['date'])
df.set_index('date', inplace=True)

# -----------------------------
# 2. Resample to daily mean for SARIMA
# -----------------------------
df_daily = df.resample('D').mean().ffill()
print(f"Daily resampled shape: {df_daily.shape}")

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
# 4. Forecast next month (31 days) after last date in dataset
# -----------------------------
last_date = df_daily.index.max()
forecast_days = 31
dates_next_month = pd.date_range(start=last_date + pd.Timedelta(days=1),
                                 periods=forecast_days, freq='D')

speed_forecast = fit_speed.get_forecast(steps=forecast_days).predicted_mean
dir_forecast = fit_dir.get_forecast(steps=forecast_days).predicted_mean

speed_forecast.index = dates_next_month
dir_forecast.index = dates_next_month

# -----------------------------
# 5. Plot last 30 days of data + forecast
# -----------------------------
plt.figure(figsize=(14,6))
plt.plot(df_daily['wind_speed_100m'][-30:], label='Wind Speed (last 30 days)')
plt.plot(df_daily['wind_direction_100m'][-30:], label='Wind Direction (last 30 days)')
plt.plot(speed_forecast, '--', label='Forecast Wind Speed (next month)')
plt.plot(dir_forecast, '--', label='Forecast Wind Direction (next month)')

plt.xlabel("Date")
plt.ylabel("Wind (m/s / degrees)")
plt.title("Wind Forecast: Last 30 days + Next Month")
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
forecast_df.to_csv("wind_forecast_next_month.csv", index_label="date")
print("Next month wind forecast saved to 'wind_forecast_next_month.csv'")
