import argparse
import json

from datetime import datetime, timezone
from time import perf_counter

from pymongo.errors import DuplicateKeyError

from src.database.storage import connect

from src.agents.alert_rules import (
    RULE_VERSION,
    evaluate_hazards,
    overall_severity
)

from src.agents.alert_messages import (
    generate_alert_messages
)

from src.agents.alert_events import (
    get_previous_assessment,
    detect_events
)


def utc_now():
    return datetime.now(timezone.utc)


def generate_alert(
    db,
    forecast,
    save=True,
    use_llm=False
):
    started = perf_counter()

    if forecast is None:
        raise RuntimeError("No forecast available")

    observation_time = forecast["observation_time"]
    forecast_time = forecast["forecast_time"]

    collection = db["alerts"]

    if save:
        existing = collection.find_one({
            "_id": observation_time
        })

        if existing is not None:
            print("Alert assessment already exists")
            return existing, False

    if utc_now() >= forecast_time:
        raise RuntimeError("Forecast has expired")

    hazards = evaluate_hazards(
        forecast["summary"]
    )

    severity = overall_severity(hazards)

    previous = get_previous_assessment(
        collection,
        observation_time
    )

    event_details = detect_events(
        hazards,
        previous
    )

    messages, message_source = generate_alert_messages(
        db,
        forecast_id=forecast["_id"],
        hazards=hazards,
        use_llm=use_llm
    )

    if utc_now() >= forecast_time:
        raise RuntimeError(
            "Forecast expired during alert generation"
        )

    document = {
        "_id": observation_time,
        "forecast_id": forecast["_id"],
        "observation_time": observation_time,
        "forecast_time": forecast_time,
        "forecast_issued_at": forecast["issued_at"],
        "rain_window_start": forecast["rain_window_start"],
        "rain_window_end": forecast["rain_window_end"],
        "created_at": utc_now(),
        "rule_version": RULE_VERSION,
        "alert_triggered": bool(hazards),
        "severity": severity,
        "hazard_count": len(hazards),
        "hazards": hazards,
        "messages": messages,
        "message_source": message_source,
        **event_details,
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
            "_id": observation_time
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

        document, created = generate_alert(
            db,
            forecast,
            save=not args.dry_run,
            use_llm=use_llm
        )

        print("\n===== ALERT ASSESSMENT =====")

        print(
            "Observation time:",
            document["observation_time"]
        )

        print(
            "Forecast time:",
            document["forecast_time"]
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
            "Hazards detected:",
            document["hazard_count"]
        )

        print("\n===== DETECTED HAZARDS =====")

        print(json.dumps(
            document["hazards"],
            indent=2,
            allow_nan=False
        ))

        print("\n===== HAZARD EVENTS =====")

        print(
            "Previous assessment available:",
            document["previous_assessment_available"]
        )

        print(json.dumps(
            document["hazard_events"],
            indent=2,
            allow_nan=False
        ))

        print(
            "Report required:",
            document["report_required"]
        )

        print("\n===== AUDIENCE MESSAGES =====")

        for audience, message in document["messages"].items():
            print(f"\n{audience}:")
            print(message)

        print("\n===== EXECUTION DETAILS =====")

        print(
            "Message source:",
            document["message_source"]
        )

        print(
            "Rule version:",
            document["rule_version"]
        )

        print(
            "Event policy version:",
            document["event_policy_version"]
        )

        print(
            "Duration:",
            document["duration_seconds"],
            "seconds"
        )

        if args.dry_run:
            print("\nDry run completed successfully")
            print("No alert records written")

            if use_llm:
                print("LLM call logging enabled")

        elif created:
            print("\nAlert assessment saved successfully")

        else:
            print("\nExisting alert assessment retained")
            print("No duplicate record created")

    finally:
        client.close()


if __name__ == "__main__":
    main()