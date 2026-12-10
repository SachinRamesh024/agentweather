from unittest.mock import patch

import pandas as pd

from src.pipelines.ingest import fetch_data
from src.data_fetching.backfill import WEATHER_VARS, AIR_VARS
from src.data_fetching.openweather import fuse, fetch_secondary


def test_primary_failure():
    index = pd.date_range(
        "2026-12-08",
        periods=3,
        freq="h",
        tz="UTC",
        name="time"
    )

    weather = pd.DataFrame(
        25.0, index=index, columns=WEATHER_VARS
    )

    air = pd.DataFrame(
        50.0, index=index, columns=AIR_VARS
    )

    with patch("src.pipelines.ingest.fetch_weather",
               side_effect=RuntimeError("API unavailable")):
        with patch("src.pipelines.ingest.fetch_air", return_value=air):
            result = fetch_data(index[0], index[-1])

    assert result[WEATHER_VARS].isna().all().all()
    assert result[AIR_VARS].notna().all().all()

    secondary = weather[["temperature_2m"]]

    merged, replaced = fuse(result, secondary)

    assert merged["temperature_2m"].notna().all()
    assert replaced.sum().sum() == 3
    assert merged[AIR_VARS].equals(result[AIR_VARS])

    print("Weather API failure and fallback: passed")

    with patch("src.pipelines.ingest.fetch_weather", return_value=weather):
        with patch("src.pipelines.ingest.fetch_air",
                   side_effect=RuntimeError("API unavailable")):
            result = fetch_data(index[0], index[-1])

    assert result[WEATHER_VARS].notna().all().all()
    assert result[AIR_VARS].isna().all().all()

    print("Air quality API failure: passed")


def test_secondary_failure():
    with patch("src.data_fetching.openweather.fetch_weather",
               side_effect=RuntimeError("API unavailable")):
        with patch("src.data_fetching.openweather.fetch_air",
                   side_effect=RuntimeError("API unavailable")):
            result = fetch_secondary()

    assert result.empty
    print("Secondary API failure: passed")


def test_source_alignment():
    index = pd.date_range(
        "2026-12-08",
        periods=2,
        freq="h",
        tz="UTC"
    )

    primary = pd.DataFrame(
        {"temperature_2m": [25.0, None]},
        index=index
    )

    secondary = pd.DataFrame(
        {"temperature_2m": [30.0, 28.0]},
        index=index + pd.Timedelta(hours=1)
    )

    merged, replaced = fuse(primary, secondary)

    assert merged.iloc[0, 0] == 25.0
    assert merged.iloc[1, 0] == 30.0
    assert len(merged) == len(primary)
    assert replaced.sum().sum() == 1

    print("Source priority and timestamp alignment: passed")


if __name__ == "__main__":
    test_primary_failure()
    test_secondary_failure()
    test_source_alignment()