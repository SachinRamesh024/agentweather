import os

import pandas as pd
import requests
from dotenv import load_dotenv

from src.data_fetching.backfill import LAT, LON

load_dotenv()

BASE_URL = "https://api.openweathermap.org/data/2.5"


def fetch(endpoint):
    key = os.getenv("OPENWEATHER_API_KEY")

    if not key:
        raise RuntimeError("OpenWeather API key is missing")

    response = requests.get(
        f"{BASE_URL}/{endpoint}",
        params={
            "lat": LAT,
            "lon": LON,
            "appid": key,
            "units": "metric"
        },
        timeout=30
    )

    if response.status_code != 200:
        raise RuntimeError(
            f"OpenWeather {endpoint}: HTTP {response.status_code}"
        )

    return response.json()


def fetch_weather():
    data = fetch("weather")
    main = data["main"]
    wind = data.get("wind", {})

    speed = wind.get("speed")

    return {
        "time": pd.to_datetime(data["dt"], unit="s", utc=True),
        "temperature_2m": main.get("temp"),
        "relative_humidity_2m": main.get("humidity"),
        "surface_pressure": main.get("grnd_level"),
        "wind_speed_10m": speed * 3.6 if speed is not None else None,
        "wind_direction_10m": wind.get("deg")
    }


def fetch_air():
    data = fetch("air_pollution")["list"][0]
    components = data["components"]

    return {
        "time": pd.to_datetime(data["dt"], unit="s", utc=True),
        "pm2_5": components.get("pm2_5"),
        "pm10": components.get("pm10"),
        "carbon_monoxide": components.get("co"),
        "nitrogen_dioxide": components.get("no2"),
        "sulphur_dioxide": components.get("so2"),
        "ozone": components.get("o3")
    }


def fetch_secondary():
    rows = []

    for name, function in (
        ("weather", fetch_weather),
        ("air pollution", fetch_air)
    ):
        try:
            rows.append(function())
        except (requests.RequestException, RuntimeError,
                KeyError, ValueError, IndexError):
            print(f"OpenWeather {name} unavailable")

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["time"] = df["time"].dt.floor("h")

    return df.groupby("time").first().sort_index()


def fuse(primary, secondary):
    aligned = secondary.reindex(
        index=primary.index,
        columns=primary.columns
    )

    replaced = primary.isna() & aligned.notna()
    merged = primary.combine_first(aligned)

    return merged, replaced


def main():
    df = fetch_secondary()

    if df.empty:
        print("No secondary observations received")
        return

    print(df.T.to_string())
    print("\nRows:", len(df))
    print("Available values:", df.notna().sum().sum())


if __name__ == "__main__":
    main()