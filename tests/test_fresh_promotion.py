import pandas as pd

from src.models.train import TARGETS, RAIN

from src.pipelines.publish_models import (
    fresh_promotion_timestamps,
    better,
    primary_metric,
    MIN_FRESH_ROWS
)


def main():
    target = next(iter(TARGETS))

    stamps = pd.date_range(
        "2026-01-01",
        periods=300,
        freq="h",
        tz="UTC"
    )

    raw = pd.DataFrame(
        {
            target: 100.0,
            RAIN: [i % 2 for i in range(300)]
        },
        index=stamps
    )

    fresh = fresh_promotion_timestamps(
        raw,
        stamps,
        stamps[200],
        target
    )

    assert fresh is None

    print("Insufficient fresh observations: passed")

    fresh = fresh_promotion_timestamps(
        raw,
        stamps,
        stamps[131],
        target
    )

    assert fresh is not None
    assert len(fresh) == MIN_FRESH_ROWS
    assert (fresh > stamps[131]).all()

    print("Minimum fresh sample requirement: passed")
    print("Previous observations excluded: passed")

    fresh = fresh_promotion_timestamps(
        raw,
        stamps,
        stamps[100],
        target
    )

    assert fresh is not None
    assert len(fresh) == 199

    print("Sufficient fresh observations: passed")

    fresh = fresh_promotion_timestamps(
        raw,
        stamps,
        stamps[100],
        RAIN
    )

    assert fresh is not None

    print("Balanced rain evaluation: passed")

    no_rain = raw.copy()
    no_rain[RAIN] = 0

    fresh = fresh_promotion_timestamps(
        no_rain,
        stamps,
        stamps[100],
        RAIN
    )

    assert fresh is None

    print("Missing positive rain samples: passed")

    all_rain = raw.copy()
    all_rain[RAIN] = 1

    fresh = fresh_promotion_timestamps(
        all_rain,
        stamps,
        stamps[100],
        RAIN
    )

    assert fresh is None

    print("Missing negative rain samples: passed")

    rare_rain = raw.copy()
    rare_rain[RAIN] = 0
    rare_rain.loc[stamps[-9:], RAIN] = 1

    fresh = fresh_promotion_timestamps(
        rare_rain,
        stamps,
        stamps[100],
        RAIN
    )

    assert fresh is None

    print("Insufficient rain class samples: passed")

    missing = raw.copy()
    missing.loc[stamps[-1], target] = float("nan")

    try:
        fresh_promotion_timestamps(
            missing,
            stamps,
            stamps[100],
            target
        )

    except ValueError:
        print("Missing evaluation target protection: passed")

    else:
        raise AssertionError(
            "Missing evaluation target was accepted"
        )

    assert primary_metric(target) == "RMSE"
    assert primary_metric(RAIN) == "F1"

    print("Selection metric verification: passed")

    assert better(
        target,
        {"RMSE": 8.0},
        {"RMSE": 10.0}
    )

    assert not better(
        target,
        {"RMSE": 12.0},
        {"RMSE": 10.0}
    )

    assert not better(
        target,
        {"RMSE": 10.0},
        {"RMSE": 10.0}
    )

    print("Regression model comparison: passed")

    assert better(
        RAIN,
        {"F1": 0.65},
        {"F1": 0.50}
    )

    assert not better(
        RAIN,
        {"F1": 0.40},
        {"F1": 0.50}
    )

    assert not better(
        RAIN,
        {"F1": 0.50},
        {"F1": 0.50}
    )

    print("Rain model comparison: passed")

    try:
        better(
            target,
            {"RMSE": float("nan")},
            {"RMSE": 10.0}
        )

    except ValueError:
        print("Invalid metric protection: passed")

    else:
        raise AssertionError(
            "Invalid metric was accepted"
        )

    print("\nAll fresh promotion helper tests passed")
    print("No database records modified")


if __name__ == "__main__":
    main()