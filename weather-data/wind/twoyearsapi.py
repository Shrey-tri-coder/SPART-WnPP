# twoyearsapi.py
import pandas as pd
import requests
import requests_cache
from retry_requests import retry

# Setup session with cache and retry
cache_session = requests_cache.CachedSession('.cache', expire_after=-1)
retry_session = retry(cache_session, retries=5, backoff_factor=0.2)

def get_hourly_data_2023_2024():
    """
    Fetch hourly wind speed and direction for 2023 and 2024 from Open-Meteo API.
    Returns a pandas DataFrame with columns: date, wind_speed_100m, wind_direction_100m
    """
    url = "https://archive-api.open-meteo.com/v1/archive"

    params = {
        "latitude": -8.5,
        "longitude": 17.5,
        "start_date": "2023-01-01",
        "end_date": "2024-12-31",
        "hourly": ["wind_speed_100m", "wind_direction_100m"],
        "wind_speed_unit": "ms",
    }

    response = retry_session.get(url, params=params)
    data = response.json()

    df = pd.DataFrame({
        "date": pd.to_datetime(data['hourly']['time']),
        "wind_speed_100m": data['hourly']['wind_speed_100m'],
        "wind_direction_100m": data['hourly']['wind_direction_100m']
    })

    return df
