import argparse
import json
import math

from datetime import datetime, timedelta, timezone
from time import perf_counter

from pymongo.errors import DuplicateKeyError

from src.database.storage import connect
from src.agents.llm_service import generate_text


REPORT_VERSION = "1.0"

PKT = timezone(timedelta(hours=5))


def utc_now():
    return datetime.now(timezone.utc)


def local_time(value):
    return value.astimezone(PKT).strftime(
        "%d %B %Y, %I:%M %p PKT"
    )


def read_prediction(predictions, target):
    value = float(predictions[target])

    if not math.isfinite(value):
        raise ValueError(
            f"Invalid prediction: {target}"
        )

    return value


def wind_direction(sin_value, cos_value):
    magnitude = math.hypot(
        sin_value, cos_value
    )

    if magnitude < 1e-6:
        return "Direction unavailable"

    degrees = math.degrees(
        math.atan2(sin_value, cos_value)
    ) % 360

    directions = [
        "N", "NE", "E", "SE",
        "S", "SW", "W", "NW"
    ]

    index = int(
        (degrees + 22.5) / 45
    ) % 8

    return (
        f"{directions[index]} "
        f"({degrees:.1f} degrees)"
    )


def build_report_options(forecast, alert):
    predictions = forecast["predictions"]

    aqi = read_prediction(
        predictions, "target_us_aqi_24h"
    )

    temperature = read_prediction(
        predictions, "target_temperature_2m_24h"
    )

    humidity = read_prediction(
        predictions, "target_relative_humidity_2m_24h"
    )

    wind = read_prediction(
        predictions, "target_wind_speed_10m_24h"
    )

    uv = read_prediction(
        predictions, "target_uv_index_24h"
    )

    precipitation = read_prediction(
        predictions, "target_precipitation_24h"
    )

    sin_value = read_prediction(
        predictions, "target_wind_dir_sin_24h"
    )

    cos_value = read_prediction(
        predictions, "target_wind_dir_cos_24h"
    )

    rain_score = read_prediction(
        predictions, "target_rain_next24h"
    )

    rain_threshold = float(
        forecast["summary"]["rain_threshold"]
    )

    if not 0 <= rain_score <= 1:
        raise ValueError("Invalid rain score")

    if not 0 <= rain_threshold <= 1:
        raise ValueError("Invalid rain threshold")

    direction = wind_direction(
        sin_value, cos_value
    )

    target_time = local_time(
        forecast["forecast_time"]
    )

    rain_start = local_time(
        forecast["rain_window_start"]
    )

    rain_end = local_time(
        forecast["rain_window_end"]
    )

    if rain_score >= rain_threshold:
        rain_decision = (
            "The model predicts rain within this window."
        )

    else:
        rain_decision = (
            "The model does not predict rain "
            "within this window."
        )

    hazards = alert["hazards"]

    if hazards:
        primary = hazards[0]["message"]

        headlines = [
            f"Hyderabad weather outlook: {primary}",
            "Hyderabad forecast highlights "
            "potential weather and air quality concerns"
        ]

        hazard_summary = " ".join(
            f"{hazard['message']} "
            f"({hazard['severity']})."
            for hazard in hazards
        )

    else:
        headlines = [
            "Hyderabad's latest weather and air quality outlook",
            "AgentWeather releases its latest Hyderabad forecast"
        ]

        hazard_summary = (
            "No configured hazard thresholds "
            "were triggered by this forecast."
        )

    return {
        "headline": headlines,

        "introduction": [
            (
                "AgentWeather has issued its latest "
                "model-based forecast for Hyderabad, Pakistan, "
                f"valid for {target_time}."
            ),
            (
                "The latest weather and air quality "
                "outlook for Hyderabad, Pakistan, "
                f"provides predictions for {target_time}."
            )
        ],

        "conditions": [
            (
                f"Temperatures are forecast to reach "
                f"{temperature:.1f} C, with relative "
                f"humidity near {humidity:.1f}%. "
                f"The predicted US AQI is {aqi:.1f}."
            ),
            (
                f"The predicted US AQI stands at {aqi:.1f}, "
                f"while temperature and relative humidity "
                f"are forecast at {temperature:.1f} C "
                f"and {humidity:.1f}%, respectively."
            )
        ],

        "wind_uv": [
            (
                f"Wind speed is predicted at {wind:.1f} km/h, "
                f"with direction {direction}. "
                f"The forecast UV index is {uv:.2f}."
            ),
            (
                f"The forecast UV index is {uv:.2f}. "
                f"Wind conditions are predicted at "
                f"{wind:.1f} km/h, with direction {direction}."
            )
        ],

        "rainfall": [
            (
                f"Hourly precipitation at the forecast "
                f"target time is predicted at "
                f"{precipitation:.3f} mm. "
                f"The rain forecast window covers "
                f"{rain_start} to {rain_end}. "
                f"The rain model score is {rain_score:.3f}, "
                f"against a decision threshold of "
                f"{rain_threshold:.3f}. "
                f"{rain_decision} "
                "The score is not a calibrated probability."
            ),
            (
                f"{rain_decision} "
                f"The rain forecast window covers "
                f"{rain_start} to {rain_end}. "
                f"The model score is {rain_score:.3f}, "
                f"with a threshold of {rain_threshold:.3f}. "
                "The score is not a calibrated probability. "
                f"Predicted hourly precipitation at the "
                f"forecast target time is "
                f"{precipitation:.3f} mm."
            )
        ],

        "hazards": [
            (
                f"Regarding potential hazards, "
                f"{hazard_summary}"
            ),
            (
                f"The hazard assessment indicates: "
                f"{hazard_summary}"
            )
        ]
    }


def validate_selection(response, options):
    selection = json.loads(response)

    if not isinstance(selection, dict):
        raise ValueError("Expected JSON object")

    if set(selection) != set(options):
        raise ValueError("Invalid report sections")

    for section, index in selection.items():
        if type(index) is not int:
            raise ValueError(
                "Selection must be an integer"
            )

        if not 0 <= index < len(options[section]):
            raise ValueError(
                "Selection outside allowed range"
            )

    return selection


def render_report(options, selection, alert):
    headline = options["headline"][
        selection["headline"]
    ]

    paragraphs = [
        choices[selection[section]]
        for section, choices in options.items()
        if section != "headline"
    ]

    if alert["alert_triggered"]:
        labels = {
            "general_public": "General public",
            "sensitive_groups": "Sensitive groups",
            "outdoor_workers": "Outdoor workers"
        }

        advice = [
            f"{label}: {alert['messages'][audience]}"
            for audience, label in labels.items()
        ]

        paragraphs.append("\n".join(advice))

    paragraphs.append(
        "This is a model-generated forecast "
        "and not an official weather warning."
    )

    return {
        "headline": headline,
        "body": "\n\n".join(paragraphs)
    }


def build_prompt(options):
    indexed_options = {
        section: {
            index: text
            for index, text in enumerate(choices)
        }
        for section, choices in options.items()
    }

    example = {
        section: 0
        for section in options
    }

    return (
        "Act as a weather news editor. "
        "Select the most appropriate headline "
        "and paragraph variation for each section. "
        "Choose only from the supplied options. "
        "Prefer clear, natural and non-repetitive wording. "
        "Return only a JSON object containing "
        "one integer index per section. "
        "Do not return arrays or additional text.\n\n"
        "Required response format:\n"
        + json.dumps(example, indent=2)
        + "\n\nAvailable options:\n"
        + json.dumps(indexed_options, indent=2)
    )


def generate_report(
    db,
    forecast,
    alert,
    save=True,
    use_llm=False
):
    started = perf_counter()

    if forecast is None:
        raise RuntimeError("No forecast available")

    if alert is None:
        raise RuntimeError("No alert assessment available")

    if alert["forecast_id"] != forecast["_id"]:
        raise ValueError(
            "Forecast and alert assessment do not match"
        )

    if alert["forecast_time"] != forecast["forecast_time"]:
        raise ValueError(
            "Forecast target times do not match"
        )

    report_id = forecast["_id"]

    collection = db["weather_reports"]

    if save:
        existing = collection.find_one({
            "_id": report_id
        })

        if existing is not None:
            print("Weather report already exists")
            return existing, False

    if utc_now() >= forecast["forecast_time"]:
        raise RuntimeError("Forecast has expired")

    options = build_report_options(
        forecast, alert
    )

    default_selection = {
        section: 0
        for section in options
    }

    fallback = render_report(
        options,
        default_selection,
        alert
    )

    result = fallback
    source = "template"

    if use_llm:
        prompt = build_prompt(options)

        def validator(response):
            selection = validate_selection(
                response, options
            )

            return render_report(
                options, selection, alert
            )

        result, source = generate_text(
            db,
            agent="weather_report",
            prompt=prompt,
            fallback=fallback,
            validator=validator,
            forecast_id=report_id
        )

    created_at = utc_now()

    if created_at >= forecast["forecast_time"]:
        raise RuntimeError(
            "Forecast expired during report generation"
        )

    document = {
        "_id": report_id,
        "forecast_id": forecast["_id"],
        "alert_id": alert["_id"],
        "observation_time": forecast["observation_time"],
        "forecast_time": forecast["forecast_time"],
        "forecast_issued_at": forecast["issued_at"],
        "created_at": created_at,
        "report_date": (
            created_at.astimezone(PKT).date().isoformat()
        ),
        "location": "Hyderabad, Pakistan",
        "report_version": REPORT_VERSION,
        "headline": result["headline"],
        "body": result["body"],
        "message_source": source,
        "alert_triggered": alert["alert_triggered"],
        "severity": alert["severity"],
        "hazard_count": alert["hazard_count"],
        "hazard_events": alert["hazard_events"],
        "duration_seconds": round(
            perf_counter() - started, 3
        )
    }

    if not save:
        return document, False

    try:
        collection.insert_one(document)

        return document, True

    except DuplicateKeyError:
        existing = collection.find_one({
            "_id": report_id
        })

        if existing is None:
            raise

        return existing, False


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dry-run",
        action="store_true"
    )

    parser.add_argument(
        "--use-llm",
        action="store_true"
    )

    parser.add_argument(
        "--template-only",
        action="store_true"
    )

    args = parser.parse_args()

    if args.use_llm and args.template_only:
        parser.error(
            "Choose either --use-llm or --template-only"
        )

    use_llm = (
        not args.template_only
        and (not args.dry_run or args.use_llm)
    )

    client, db = connect()

    try:
        forecast = db["forecasts"].find_one(
            {},
            sort=[("observation_time", -1)]
        )

        if forecast is None:
            raise RuntimeError("No forecast available")

        alert = db["alerts"].find_one({
            "forecast_id": forecast["_id"]
        })

        document, created = generate_report(
            db,
            forecast,
            alert,
            save=not args.dry_run,
            use_llm=use_llm
        )

        print("\n===== WEATHER REPORT =====")

        print("\n" + document["headline"])
        print("\n" + document["body"])

        print("\n===== REPORT DETAILS =====")

        print(
            "Forecast time:",
            local_time(document["forecast_time"])
        )

        print(
            "Report date:",
            document["report_date"]
        )

        print(
            "Alert triggered:",
            document["alert_triggered"]
        )

        print(
            "Overall severity:",
            document["severity"]
        )

        print(
            "Message source:",
            document["message_source"]
        )

        print(
            "Report version:",
            document["report_version"]
        )

        print(
            "Duration:",
            document["duration_seconds"],
            "seconds"
        )

        if args.dry_run:
            print("\nDry run completed successfully")
            print("No weather reports written")

            if use_llm:
                print("LLM call logging enabled")

        elif created:
            print("\nWeather report saved successfully")

        else:
            print("\nExisting weather report retained")
            print("No duplicate report created")

    finally:
        client.close()


if __name__ == "__main__":
    main()