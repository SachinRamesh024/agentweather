import os

from datetime import datetime, timezone
from time import perf_counter

import requests


GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"

TIMEOUT = (5, 30)

SYSTEM_PROMPT = (
    "You are the language generation component of AgentWeather. "
    "Use only the supplied forecast information. "
    "Do not invent measurements, locations, hazards or probabilities. "
    "Do not change hazard classifications or severity levels. "
    "Describe predictions as forecasts, not confirmed observations. "
    "Do not present project alerts as official government warnings. "
    "Follow the requested output format exactly."
)


def utc_now():
    return datetime.now(timezone.utc)


def configured_providers():
    providers = []

    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    if groq_key:
        providers.append({
            "provider": "groq",
            "model": os.getenv(
                "GROQ_MODEL",
                DEFAULT_GROQ_MODEL
            ).strip() or DEFAULT_GROQ_MODEL,
            "key": groq_key
        })

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model = os.getenv("GEMINI_MODEL", "").strip()

    if gemini_key and gemini_model:
        providers.append({
            "provider": "gemini",
            "model": gemini_model,
            "key": gemini_key
        })

    return providers


def request_groq(config, prompt):
    payload = {
        "model": config["model"],
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.2,
        "max_completion_tokens": 2048
    }

    if config["model"].startswith("openai/gpt-oss"):
        payload["reasoning_effort"] = "low"

    return requests.post(
        GROQ_URL,
        headers={
            "Authorization": f"Bearer {config['key']}",
            "Content-Type": "application/json"
        },
        json=payload,
        timeout=TIMEOUT
    )


def request_gemini(config, prompt):
    url = (
        "https://generativelanguage.googleapis.com/v1beta/"
        f"models/{config['model']}:generateContent"
    )

    return requests.post(
        url,
        headers={
            "x-goog-api-key": config["key"],
            "Content-Type": "application/json"
        },
        json={
            "systemInstruction": {
                "parts": [
                    {"text": SYSTEM_PROMPT}
                ]
            },
            "contents": [
                {
                    "parts": [
                        {"text": prompt}
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 2048
            }
        },
        timeout=TIMEOUT
    )


def extract_response(provider, payload):
    if provider == "groq":
        choice = payload["choices"][0]

        if choice.get("finish_reason") != "stop":
            raise ValueError("Incomplete Groq response")

        response = choice["message"]["content"]

    elif provider == "gemini":
        candidate = payload["candidates"][0]

        if candidate.get("finishReason") != "STOP":
            raise ValueError("Incomplete Gemini response")

        parts = candidate["content"]["parts"]

        response = "\n".join(
            part["text"]
            for part in parts
            if "text" in part and not part.get("thought")
        )

    else:
        raise ValueError("Unsupported LLM provider")

    if not isinstance(response, str):
        raise ValueError("Invalid response type")

    response = response.strip()

    if not response:
        raise ValueError("Empty LLM response")

    return response


def call_provider(config, prompt):
    if config["provider"] == "groq":
        return request_groq(config, prompt)

    if config["provider"] == "gemini":
        return request_gemini(config, prompt)

    raise ValueError("Unsupported LLM provider")


def generate_text(
    db,
    agent,
    prompt,
    fallback,
    validator=None,
    forecast_id=None,
    log_calls=True
):
    providers = configured_providers()

    for config in providers:
        started = perf_counter()
        created_at = utc_now()

        response_text = None
        http_status = None
        error = None
        result = None
        status = "failed"

        try:
            response = call_provider(config, prompt)

            http_status = response.status_code

            response.raise_for_status()

            response_text = extract_response(
                config["provider"],
                response.json()
            )

            if validator is not None:
                result = validator(response_text)

                if result is None:
                    raise ValueError(
                        "Response validation failed"
                    )
            else:
                result = response_text

            status = "success"

        except requests.Timeout:
            error = "Timeout"

        except requests.HTTPError:
            error = f"HTTP {http_status}"

        except requests.RequestException as exc:
            error = type(exc).__name__

        except (
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            AttributeError
        ) as exc:
            error = type(exc).__name__

        latency_ms = round(
            (perf_counter() - started) * 1000,
            2
        )

        if log_calls:
            db["agent_call_logs"].insert_one({
                "agent": agent,
                "forecast_id": forecast_id,
                "provider": config["provider"],
                "model": config["model"],
                "system_prompt": SYSTEM_PROMPT,
                "prompt": prompt,
                "response": response_text,
                "latency_ms": latency_ms,
                "status": status,
                "http_status": http_status,
                "error": error,
                "created_at": created_at
            })

        if status == "success":
            print(
                f"LLM success: {config['provider']} "
                f"| {latency_ms} ms"
            )

            return result, config["provider"]

        print(
            f"LLM failed: {config['provider']} "
            f"| {error}"
        )

    print("Using template fallback")

    return fallback, "template"