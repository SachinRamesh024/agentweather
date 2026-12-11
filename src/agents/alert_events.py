from datetime import timedelta

from src.agents.alert_rules import SEVERITY


EVENT_POLICY_VERSION = "1.0"


def get_previous_assessment(collection, observation_time):
    previous_time = observation_time - timedelta(hours=1)

    records = collection.find(
        {"_id": previous_time},
        limit=1
    )

    return next(iter(records), None)


def detect_events(hazards, previous):
    current_hazards = {
        hazard["metric"]: hazard
        for hazard in hazards
    }

    previous_hazards = {}

    if previous is not None:
        previous_hazards = {
            hazard["metric"]: hazard
            for hazard in previous["hazards"]
        }

    events = []

    for metric, current in current_hazards.items():
        old = previous_hazards.get(metric)

        current_severity = current["severity"]

        if old is None:
            event_type = "new"
            previous_severity = None

        else:
            previous_severity = old["severity"]

            current_rank = SEVERITY[current_severity]
            previous_rank = SEVERITY[previous_severity]

            if current_rank > previous_rank:
                event_type = "escalated"

            elif current_rank < previous_rank:
                event_type = "de_escalated"

            else:
                event_type = "ongoing"

        events.append({
            "metric": metric,
            "event": event_type,
            "previous_severity": previous_severity,
            "current_severity": current_severity,
            "previous_value": (
                old["value"] if old is not None else None
            ),
            "current_value": current["value"]
        })

    for metric, old in previous_hazards.items():
        if metric not in current_hazards:
            events.append({
                "metric": metric,
                "event": "cleared",
                "previous_severity": old["severity"],
                "current_severity": None,
                "previous_value": old["value"],
                "current_value": None
            })

    report_required = any(
        event["event"] in {"new", "escalated"}
        for event in events
    )

    return {
        "event_policy_version": EVENT_POLICY_VERSION,
        "previous_assessment_id": (
            previous["_id"] if previous is not None else None
        ),
        "previous_assessment_available": previous is not None,
        "hazard_events": events,
        "report_required": report_required
    }