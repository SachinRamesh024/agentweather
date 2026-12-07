import sys

import numpy as np
import pandas as pd

HORIZON = 24
MAX_GAP_HOURS = 3
MAX_FILL_HOURS = 24
HISTORY_HOURS = 96
RAIN_THRESHOLD_MM = 0.1

CORE = ["us_aqi", "temperature_2m", "relative_humidity_2m",
        "wind_speed_10m", "uv_index", "precipitation"]
LAGS = (1, 3, 6, 12, 24)
POLLUTANTS = ["pm10", "pm2_5", "carbon_monoxide", "nitrogen_dioxide",
              "sulphur_dioxide", "ozone"]
RAW_COLUMNS = ["temperature_2m", "relative_humidity_2m", "precipitation",
               "wind_speed_10m", "wind_direction_10m", "surface_pressure",
               "us_aqi"] + POLLUTANTS + ["uv_index"]


def hourly_data(raw):
    df = raw[RAW_COLUMNS].copy()
    df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)
    df = df[~df.index.isna()].sort_index()
    if df.empty:
        raise ValueError("No observations available")

    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    for col in ["us_aqi", "wind_speed_10m", "uv_index", "precipitation"] + POLLUTANTS:
        df[col] = df[col].where(df[col] >= 0)
    df["temperature_2m"] = df["temperature_2m"].where(df["temperature_2m"] >= -273.15)
    df["surface_pressure"] = df["surface_pressure"].where(df["surface_pressure"] > 0)
    df["relative_humidity_2m"] = df["relative_humidity_2m"].where(
        df["relative_humidity_2m"].between(0, 100))
    direction = df.pop("wind_direction_10m")
    rad = np.deg2rad(direction.where(direction.between(0, 360)))
    df["wind_dir_sin"] = np.sin(rad)
    df["wind_dir_cos"] = np.cos(rad)

    df = df.groupby(df.index.floor("h")).mean()
    norm = np.hypot(df["wind_dir_sin"], df["wind_dir_cos"])
    for col in ("wind_dir_sin", "wind_dir_cos"):
        df[col] = df[col] / norm.where(norm > 1e-8)

    full = pd.date_range(df.index.min(), df.index.max(), freq="h", name="time")
    return df.reindex(full)


def gap_lengths(s):
    missing = s.isna()
    groups = missing.ne(missing.shift(fill_value=False)).cumsum()
    return missing.groupby(groups).transform("sum")


def fill_gaps(s, log_scale=False):
    missing = s.isna()
    lengths = gap_lengths(s)
    short = missing & (lengths <= MAX_GAP_HOURS)
    medium = missing & lengths.between(MAX_GAP_HOURS + 1, MAX_FILL_HOURS)

    if log_scale:
        values = np.expm1(np.log1p(s).interpolate(method="time", limit_area="inside"))
    else:
        values = s.interpolate(method="time", limit_area="inside")

    if len(s) and missing.iloc[-1]:
        trailing = missing & (s.notna().cumsum() == s.notna().sum())
        values = values.where(~trailing, s.ffill())

    result = s.copy()
    result.loc[short] = values.loc[short]
    result.loc[medium] = s.shift(24).loc[medium]
    return result


def fill_observations(observed):
    df = observed.copy()
    for col in df.columns:
        if df[col].isna().any():
            df[col] = fill_gaps(df[col], log_scale=(col == "pm2_5"))
    df["was_imputed"] = (observed.isna() & df.notna()).any(axis=1)
    return df


def impute(raw):
    return fill_observations(hourly_data(raw))


def make_features(df):
    idx = df.index
    f = df.drop(columns="was_imputed").copy()

    f["hour"] = idx.hour
    f["day_of_week"] = idx.day_of_week
    f["month"] = idx.month
    f["hour_sin"] = np.sin(2 * np.pi * idx.hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * idx.hour / 24)
    f["month_sin"] = np.sin(2 * np.pi * (idx.month - 1) / 12)
    f["month_cos"] = np.cos(2 * np.pi * (idx.month - 1) / 12)

    for c in CORE:
        for lag in LAGS:
            f[f"{c}_lag{lag}h"] = df[c].shift(lag)
        f[f"{c}_roll6h_mean"] = df[c].rolling(6).mean()
        f[f"{c}_roll24h_mean"] = df[c].rolling(24).mean()
    f["us_aqi_lag48h"] = df["us_aqi"].shift(48)
    f["us_aqi_roll24h_std"] = df["us_aqi"].rolling(24).std()
    f["wind_speed_roll24h_std"] = df["wind_speed_10m"].rolling(24).std()
    f["pm2_5_roll24h_mean"] = df["pm2_5"].rolling(24).mean()

    for c in ["us_aqi", "temperature_2m", "relative_humidity_2m", "surface_pressure"]:
        f[f"{c}_change1h"] = df[c].diff(1)
        f[f"{c}_change3h"] = df[c].diff(3)

    f["heat_humidity"] = df["temperature_2m"] * df["relative_humidity_2m"] / 100
    f["was_imputed"] = df["was_imputed"]
    rain = df["precipitation"].gt(RAIN_THRESHOLD_MM).astype(float)
    rain = rain.where(df["precipitation"].notna())
    f["rain_last24h"] = rain.rolling(HORIZON, min_periods=HORIZON).max()
    return f


def build_features(raw, with_targets=True):
    observed = hourly_data(raw)
    f = make_features(fill_observations(observed))

    missing_rows = np.flatnonzero(observed.isna().any(axis=1).to_numpy())
    for pos in missing_rows:
        available = observed.iloc[max(0, pos - HISTORY_HOURS + 1):pos + 1]
        f.iloc[pos] = make_features(fill_observations(available)).iloc[-1]

    if not with_targets:
        return f

    t = pd.DataFrame(index=observed.index)
    for c in CORE + ["wind_dir_sin", "wind_dir_cos"]:
        t[f"target_{c}_24h"] = observed[c].shift(-HORIZON)

    rain = observed["precipitation"].gt(RAIN_THRESHOLD_MM).astype(float)
    rain = rain.where(observed["precipitation"].notna())
    t["target_rain_next24h"] = (
        rain[::-1].rolling(HORIZON, min_periods=HORIZON).max()[::-1].shift(-1)
    )

    long_gap = pd.Series(False, index=observed.index)
    for col in observed.columns:
        long_gap |= gap_lengths(observed[col]) > MAX_FILL_HOURS
    t.loc[long_gap, :] = np.nan
    return pd.concat([f, t], axis=1)


def main():
    raw = pd.read_csv("data/raw_history.csv", parse_dates=["time"], index_col="time")
    out = build_features(raw)
    target_cols = [c for c in out.columns if c.startswith("target_")]
    feature_cols = [c for c in out.columns if c not in target_cols]
    ready = out.dropna()

    print(f"Rows total: {len(out)}")
    print(f"Feature columns: {len(feature_cols)}   Target columns: {len(target_cols)}")
    print(f"Rows with all features and targets: {len(ready)}")
    print(f"Rows with missing or excluded targets: {out[target_cols].isna().any(axis=1).sum()}")
    print(f"Rows imputed at forecast time: {int(out['was_imputed'].sum())}")
    print(f"Rain next 24h share: {ready['target_rain_next24h'].mean() * 100:.2f}%")
    print("\nMissing values per column (top 5):")
    print(out.isna().sum().sort_values(ascending=False).head(5))
    out.to_csv("data/features.csv")
    print("\nSaved to data/features.csv")


def validate_imputation(raw):
    observed = hourly_data(raw)
    print("\nImputation validation on hidden observations")
    for col in ["us_aqi", "pm2_5"]:
        s = observed[col]
        if s.notna().sum() < 100:
            print(f"{col}: insufficient observations")
            continue
        for length in (2, 6, 24):
            starts = np.arange(24, len(s) - length)
            if len(starts) == 0:
                continue
            regular = starts[np.linspace(0, len(starts) - 1, 20, dtype=int)]
            ranked = s.iloc[starts].dropna().nlargest(20).index
            peaks = s.index.get_indexer(ranked)
            for label, positions in [("regular", regular), ("high values", peaks)]:
                actual, filled, live = [], [], []
                for pos in np.unique(positions):
                    truth = s.iloc[pos:pos + length]
                    if truth.isna().any():
                        continue
                    sample = s.iloc[pos - 24:pos + length + 1].copy()
                    sample.loc[truth.index] = np.nan
                    estimates = fill_gaps(sample, log_scale=(col == "pm2_5"))
                    actual.extend(truth.to_numpy())
                    filled.extend(estimates.loc[truth.index].to_numpy())
                    for stamp in truth.index:
                        prefix = fill_gaps(sample.loc[:stamp], log_scale=(col == "pm2_5"))
                        live.append(prefix.iloc[-1])
                actual = np.asarray(actual, dtype=float)
                for mode, predictions in [("closed", filled), ("live", live)]:
                    predictions = np.asarray(predictions, dtype=float)
                    valid = np.isfinite(predictions) & np.isfinite(actual)
                    if not valid.any():
                        continue
                    error = predictions[valid] - actual[valid]
                    print(f"{col:8s} {length}h {label:11s} {mode:6s} "
                          f"MAE={np.abs(error).mean():.3f} "
                          f"bias={error.mean():+.3f} "
                          f"coverage={valid.sum()}/{len(actual)}")
                    if col == "us_aqi" and label == "high values":
                        hazardous = actual >= 101
                        missed = hazardous & (~np.isfinite(predictions) | (predictions < 101))
                        if hazardous.any():
                            print(f"  AQI >= 101 missed: {missed.sum()}/{hazardous.sum()}")


def selftest():
    raw = pd.read_csv("data/raw_history.csv", parse_dates=["time"], index_col="time")
    sample = raw.iloc[:500].copy()
    assert len(sample) == 500
    sample = sample.sort_index()
    index = sample.index
    broken = sample.drop(index[list(range(100, 102)) + list(range(200, 206))
                               + list(range(300, 330))])
    out = impute(broken)
    assert len(out) == 500
    assert out.loc[index[100:102], "us_aqi"].notna().all()
    assert out.loc[index[200:206], "us_aqi"].notna().all()
    assert out.loc[index[300:330], "us_aqi"].isna().all()
    assert out.loc[index[100:102], "was_imputed"].all()
    assert out.loc[index[200:206], "was_imputed"].all()
    assert not out.loc[index[300:330], "was_imputed"].any()
    np.testing.assert_allclose(out.loc[index[200:206], "us_aqi"],
                               sample.loc[index[176:182], "us_aqi"])
    print("Hourly alignment, gap rules and imputation flags: passed")

    s = pd.Series([1.0, np.nan, 9.0], index=pd.date_range("2025-01-01", periods=3, freq="h"))
    assert np.isclose(fill_gaps(s, log_scale=True).iloc[1], np.sqrt(20) - 1)
    print("PM2.5 log-scale interpolation: passed")

    f = build_features(broken)
    assert pd.isna(f.loc[index[76], "target_us_aqi_24h"])
    assert pd.isna(f.loc[index[99], "target_rain_next24h"])
    assert f.loc[index[300:330], [c for c in f if c.startswith("target_")]].isna().all().all()
    assert f.iloc[-HORIZON:][[c for c in f if c.startswith("target_")]].isna().all().all()
    print("Missing targets, long gaps and forecast-only rows: passed")

    columns = [c for c in f if not c.startswith("target_")]
    for pos in (99, 100, 101, 102, 103, 200, 203, 206, 300, 304, 324, 330, 350):
        available = broken.reindex(index[:pos + 1])
        for history in (available, available.iloc[-HISTORY_HOURS:]):
            prefix = build_features(history, with_targets=False)
            np.testing.assert_allclose(f.loc[index[pos], columns].to_numpy(dtype=float),
                                       prefix.iloc[-1].to_numpy(dtype=float), equal_nan=True)
    print("Historical/live feature consistency: passed")

    live = build_features(sample.iloc[-HISTORY_HOURS:], with_targets=False)
    assert live.iloc[-1].notna().all()
    print("Live feature generation: passed")

    extra = sample.iloc[:2].copy()
    extra.index = pd.DatetimeIndex([index[0], index[0] + pd.Timedelta(minutes=30)])
    extra["wind_direction_10m"] = [350, 10]
    extra["relative_humidity_2m"] = [120, 50]
    aligned = hourly_data(extra)
    assert len(aligned) == 1
    assert np.isclose(aligned["wind_dir_sin"].iloc[0], 0)
    assert np.isclose(aligned["wind_dir_cos"].iloc[0], 1)
    assert aligned["relative_humidity_2m"].iloc[0] == 50
    print("Hourly averaging, circular wind and invalid values: passed")
    validate_imputation(raw)


if __name__ == "__main__":
    selftest() if "--test" in sys.argv else main()
