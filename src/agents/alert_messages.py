import json

from src.agents.alert_rules import (
    AUDIENCES,
    ADVICE,
    template_messages
)

from src.agents.llm_service import generate_text


ALTERNATIVE_ADVICE = {
    "us_aqi": {
        "general_public":
            "Avoid unnecessary strenuous outdoor activity.",
        "sensitive_groups":
            "Plan less demanding activities in cleaner indoor air.",
        "outdoor_workers":
            "Adjust demanding outdoor tasks and take indoor breaks."
    },
    "temperature": {
        "general_public":
            "Keep cool, drink water and limit exposure to heat.",
        "sensitive_groups":
            "Remain in a cool place during hot conditions.",
        "outdoor_workers":
            "Take regular cooling breaks and drink water."
    },
    "humidity": {
        "general_public":
            "Reduce physical exertion in hot and humid weather.",
        "sensitive_groups":
            "Stay cool and avoid strenuous outdoor activities.",
        "outdoor_workers":
            "Allow additional recovery time between demanding tasks."
    },
    "uv_index": {
        "general_public":
            "Seek shade and use appropriate sun protection.",
        "sensitive_groups":
            "Avoid unnecessary exposure to direct sunlight.",
        "outdoor_workers":
            "Wear sun-protective clothing and use shaded rest areas."
    },
    "wind_speed": {
        "general_public":
            "Keep loose outdoor belongings secured.",
        "sensitive_groups":
            "Use caution when visiting exposed outdoor locations.",
        "outdoor_workers":
            "Secure equipment and review workplace wind restrictions."
    },
    "precipitation": {
        "general_public":
            "Travel cautiously and avoid flooded roads.",
        "sensitive_groups":
            "Consider postponing unnecessary outdoor travel.",
        "outdoor_workers":
            "Check wet surfaces and outdoor working conditions."
    },
    "rain_probability": {
        "general_public":
            "Keep rain protection available when going outdoors.",
        "sensitive_groups":
            "Consider possible rainfall when planning activities.",
        "outdoor_workers":
            "Prepare suitable rain protection and check forecast updates."
    }
}


def advice_options(hazard, audience):
    metric = hazard["metric"]

    if metric == "us_aqi" and hazard["severity"] == "severe":
        options = {
            "general_public": [
                "Avoid strenuous outdoor activity.",
                "Reduce outdoor exposure and remain in cleaner indoor air."
            ],
            "sensitive_groups": [
                "Avoid outdoor physical activity where possible.",
                "Stay in cleaner indoor air and minimize outdoor exposure."
            ],
            "outdoor_workers": [
                "Review whether outdoor work can be postponed.",
                "Follow workplace air quality procedures and reduce exposure."
            ]
        }

        return options[audience]

    return [
        ADVICE[metric][audience],
        ALTERNATIVE_ADVICE[metric][audience]
    ]


def build_options(hazards):
    return {
        audience: {
            hazard["metric"]: advice_options(
                hazard, audience
            )
            for hazard in hazards
        }
        for audience in AUDIENCES
    }


def render_messages(hazards, selections):
    messages = {}

    for audience in AUDIENCES:
        parts = []

        for hazard in hazards:
            metric = hazard["metric"]
            value = hazard["value"]
            unit = hazard["unit"]

            if metric == "rain_probability":
                value_text = (
                    f"rain score {value:.3f}; "
                    "not a calibrated probability"
                )
            else:
                value_text = f"{value:.1f} {unit}"

            parts.append(
                f"{hazard['message']} ({value_text}). "
                f"{selections[audience][metric]}"
            )

        messages[audience] = " ".join(parts)

    return messages


def default_selections(options):
    return {
        audience: {
            metric: choices[0]
            for metric, choices in metrics.items()
        }
        for audience, metrics in options.items()
    }


def validate_selections(response, options):
    selections = json.loads(response)

    if not isinstance(selections, dict):
        raise ValueError("Expected JSON object")

    if set(selections) != set(AUDIENCES):
        raise ValueError("Invalid audience keys")

    for audience in AUDIENCES:
        selected = selections[audience]
        allowed = options[audience]

        if not isinstance(selected, dict):
            raise ValueError("Invalid audience content")

        if set(selected) != set(allowed):
            raise ValueError("Invalid hazard keys")

        for metric, advice in selected.items():
            if not isinstance(advice, str):
                raise ValueError("Invalid recommendation")

            if advice not in allowed[metric]:
                raise ValueError("Unapproved recommendation")

    return selections


def build_prompt(hazards, options):
    return (
        "Select one approved recommendation for each "
        "detected hazard and each audience in Hyderabad, Pakistan.\n"
        "Return only a valid JSON object.\n"
        "Use the audience names as top-level keys and "
        "hazard metric names as nested keys.\n"
        "Copy exactly one approved recommendation for "
        "each audience and hazard.\n"
        "Do not paraphrase or add extra text.\n"
        "Do not omit any audience or hazard.\n\n"
        "Detected hazards:\n"
        + json.dumps(hazards, indent=2, allow_nan=False)
        + "\n\nApproved recommendations:\n"
        + json.dumps(options, indent=2)
    )


def generate_alert_messages(
    db,
    forecast_id,
    hazards,
    use_llm=True
):
    if not hazards:
        return template_messages([]), "template"

    options = build_options(hazards)

    fallback = render_messages(
        hazards,
        default_selections(options)
    )

    if not use_llm:
        return fallback, "template"

    prompt = build_prompt(hazards, options)

    def validator(response):
        selections = validate_selections(
            response, options
        )

        return render_messages(
            hazards, selections
        )

    return generate_text(
        db,
        agent="alert",
        prompt=prompt,
        fallback=fallback,
        validator=validator,
        forecast_id=forecast_id
    )