import hashlib
import zlib

import numpy as np
import pandas as pd

SNAPSHOT_VERSION = 1
MAX_ROWS = 96


def capture_history(raw, features, observation_time):
    names = list(features)
    frame = raw.loc[:, names].tail(MAX_ROWS)
    index = pd.DatetimeIndex(pd.to_datetime(frame.index, utc=True))
    if not names or len(names) != len(set(names)) or len(names) > 78:
        raise ValueError("Invalid snapshot features")
    if (frame.empty or not index.is_unique or not index.is_monotonic_increasing
            or not (index == index.floor('h')).all()
            or index[-1] != pd.Timestamp(observation_time)):
        raise ValueError("Invalid snapshot timestamps")
    values = np.asarray(frame, dtype='<f8', order='C')
    if not np.isfinite(values[-1]).all():
        raise ValueError("Incomplete forecast inputs")
    payload = values.tobytes()
    return {"version": SNAPSHOT_VERSION, "features": names,
            "timestamps": [stamp.isoformat() for stamp in index],
            "encoding": "zlib_float64_le", "values": zlib.compress(payload),
            "sha256": hashlib.sha256(payload).hexdigest()}


def restore_history(forecast):
    snapshot = forecast.get("input_history")
    if snapshot is None:
        if forecast.get("input_history_retention"):
            raise ValueError("Original input history removed by retention policy")
        raise ValueError("Forecast predates exact input history capture")
    if snapshot["version"] != SNAPSHOT_VERSION or snapshot["encoding"] != "zlib_float64_le":
        raise ValueError("Unsupported input snapshot")
    names = snapshot["features"]
    index = pd.DatetimeIndex(pd.to_datetime(snapshot["timestamps"], utc=True))
    if (not 1 <= len(index) <= MAX_ROWS or not 1 <= len(names) <= 78
            or len(set(names)) != len(names) or not index.is_unique
            or not index.is_monotonic_increasing or not (index == index.floor('h')).all()
            or index[-1] != pd.Timestamp(forecast["observation_time"])):
        raise ValueError("Invalid snapshot schema")
    expected = len(index) * len(names) * 8
    decoder = zlib.decompressobj()
    payload = decoder.decompress(snapshot["values"], expected + 1)
    if (len(payload) != expected or not decoder.eof or decoder.unused_data
            or hashlib.sha256(payload).hexdigest() != snapshot["sha256"]):
        raise ValueError("Input snapshot integrity check failed")
    frame = pd.DataFrame(np.frombuffer(payload, dtype='<f8').reshape(len(index), len(names)),
                         index=index, columns=names)
    current = forecast["input_features"]
    if set(current) != set(names) or not np.isfinite(frame.iloc[-1]).all():
        raise ValueError("Snapshot current feature schema mismatch")
    if not np.array_equal(frame.iloc[-1].to_numpy(), [current[name] for name in names]):
        raise ValueError("Snapshot differs from forecast inputs")
    return frame
