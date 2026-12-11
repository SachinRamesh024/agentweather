import math


RULE_VERSION = "1.0"

SEVERITY = {
    "advisory": 1,
    "warning": 2,
    "severe": 3
}

AUDIENCES = (
    "general_public",
    "sensitive_groups",
    "outdoor_workers"
)


def read_value(summary, name, minimum=None, maximum=None):
    value = float(summary[name])

    if not math.isfinite(value):
        raise ValueError(f"Invalid forecast value: {name}")

    if minimum is not None and value < minimum:
        raise ValueError(f"Value below minimum: {name}")

    if maximum is not None and value > maximum:
        raise ValueError(f"Value above maximum: {name}")

    return value


def evaluate_hazards(summary):
    aqi = read_value(summary, "us_aqi", 0)
    temperature = read_value(summary, "temperature_2m")
    humidity = read_value(
        summary, "relative_humidity_2m", 0, 100
    )
    uv = read_value(summary, "uv_index", 0)
    wind = read_value(summary, "wind_speed_10m", 0)
    rain = read_value(summary, "precipitation", 0)
    rain_score = read_value(summary, "rain_score", 0, 1)
    rain_threshold = read_value(
        summary, "rain_threshold", 0, 1
    )

    hazards = []

    def add(metric, severity, value, threshold, unit, message):
        hazards.append({
            "metric": metric,
            "severity": severity,
            "value": value,
            "threshold": threshold,
            "unit": unit,
            "message": message
        })

    if aqi >= 201:
        add(
            "us_aqi", "severe", aqi, 201, "AQI",
            "Very unhealthy or worse air quality predicted"
        )
    elif aqi >= 151:
        add(
            "us_aqi", "warning", aqi, 151, "AQI",
            "Unhealthy air quality predicted"
        )
    elif aqi >= 101:
        add(
            "us_aqi", "advisory", aqi, 101, "AQI",
            "Unhealthy air quality for sensitive groups predicted"
        )

    if temperature >= 45:
        add(
            "temperature", "severe", temperature, 45, "C",
            "Extreme heat predicted"
        )
    elif temperature >= 40:
        add(
            "temperature", "warning", temperature, 40, "C",
            "High temperature predicted"
        )

    if uv >= 11:
        add(
            "uv_index", "severe", uv, 11, "UV index",
            "Extreme ultraviolet exposure predicted"
        )
    elif uv >= 8:
        add(
            "uv_index", "warning", uv, 8, "UV index",
            "Very high ultraviolet exposure predicted"
        )
    elif uv >= 6:
        add(
            "uv_index", "advisory", uv, 6, "UV index",
            "High ultraviolet exposure predicted"
        )

    if wind >= 30:
        add(
            "wind_speed", "severe", wind, 30, "km/h",
            "Wind exceeds the severe project threshold"
        )
    elif wind >= 25:
        add(
            "wind_speed", "advisory", wind, 25, "km/h",
            "Elevated wind speed predicted"
        )

    if rain >= 5:
        add(
            "precipitation", "severe", rain, 5, "mm/h",
            "Rainfall exceeds the severe project threshold"
        )
    elif rain >= 2:
        add(
            "precipitation", "warning", rain, 2, "mm/h",
            "Elevated hourly rainfall predicted"
        )

    if humidity >= 70 and temperature >= 40:
        add(
            "humidity", "warning", humidity, 70, "%",
            f"Combined heat and humidity risk at "
            f"{temperature:.1f} C"
        )
        hazards[-1]["temperature_c"] = temperature
        hazards[-1]["temperature_threshold_c"] = 40

    elif humidity >= 60 and temperature >= 35:
        add(
            "humidity", "advisory", humidity, 60, "%",
            f"Combined heat and humidity risk at "
            f"{temperature:.1f} C"
        )
        hazards[-1]["temperature_c"] = temperature
        hazards[-1]["temperature_threshold_c"] = 35

    if rain_score >= rain_threshold:
        add(
            "rain_probability",
            "advisory",
            rain_score,
            rain_threshold,
            "score",
            "Rain predicted within the forecast rain window"
        )

    return sorted(
        hazards,
        key=lambda hazard: SEVERITY[hazard["severity"]],
        reverse=True
    )


def overall_severity(hazards):
    if not hazards:
        return "none"

    return max(
        (hazard["severity"] for hazard in hazards),
        key=lambda severity: SEVERITY[severity]
    )


ADVICE = {
    "us_aqi": {
        "general_public":
            "Reduce prolonged outdoor exertion if air quality worsens.",
        "sensitive_groups":
            "Limit prolonged or strenuous outdoor activity.",
        "outdoor_workers":
            "Reduce strenuous outdoor tasks and take breaks "
            "in cleaner indoor air where possible."
    },
    "temperature": {
        "general_public":
            "Stay hydrated and avoid unnecessary exposure to heat.",
        "sensitive_groups":
            "Stay in a cool environment and limit heat exposure.",
        "outdoor_workers":
            "Schedule cooling breaks and maintain hydration."
    },
    "humidity": {
        "general_public":
            "Limit strenuous activity in hot and humid conditions.",
        "sensitive_groups":
            "Avoid prolonged exposure to hot and humid conditions.",
        "outdoor_workers":
            "Increase rest breaks and monitor signs of heat stress."
    },
    "uv_index": {
        "general_public":
            "Use sunscreen, protective clothing and shade.",
        "sensitive_groups":
            "Minimize direct sun exposure.",
        "outdoor_workers":
            "Use sun protection and take breaks in shaded areas."
    },
    "wind_speed": {
        "general_public":
            "Secure loose outdoor objects.",
        "sensitive_groups":
            "Take care in exposed outdoor areas.",
        "outdoor_workers":
            "Check equipment and follow site-specific wind limits."
    },
    "precipitation": {
        "general_public":
            "Exercise caution on wet roads and avoid flooded areas.",
        "sensitive_groups":
            "Limit unnecessary travel if conditions deteriorate.",
        "outdoor_workers":
            "Review outdoor work conditions and slippery surfaces."
    },
    "rain_probability": {
        "general_public":
            "Carry rain protection if travelling.",
        "sensitive_groups":
            "Plan outdoor activities with possible rain in mind.",
        "outdoor_workers":
            "Prepare rain protection and monitor updated forecasts."
    }
}


def template_messages(hazards):
    if not hazards:
        return {
            audience: "No configured hazard thresholds were triggered."
            for audience in AUDIENCES
        }

    messages = {}

    for audience in AUDIENCES:
        parts = []

        for hazard in hazards:
            value = hazard["value"]
            unit = hazard["unit"]

            if hazard["metric"] == "rain_probability":
                value_text = f"rain score {value * 100:.1f}%"
            else:
                value_text = f"{value:.1f} {unit}"

            parts.append(
                f"{hazard['message']} ({value_text}). "
                f"{ADVICE[hazard['metric']][audience]}"
            )

        messages[audience] = " ".join(parts)

    return messages