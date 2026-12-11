import argparse
from datetime import datetime, timezone
from pprint import pprint
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END

from src.database.storage import connect
from src.pipelines.hourly_pipeline import main as ingest_hour, completed_hour
from src.agents.forecast_agent import generate_forecast
from src.agents.alert_agent import generate_alert
from src.agents.drift_agent import run_drift
from src.agents.retraining_dispatch import handle_retraining
from src.agents.weather_report_agent import generate_report, PKT


GRAPH_VERSION = "1.0"


class AgentState(TypedDict, total=False):
    observation_time: datetime
    forecast: dict
    alert: dict
    drift: dict
    retraining: dict
    report: dict
    report_reasons: list[str]


def utc_now():
    return datetime.now(timezone.utc)


def report_reasons(db, hour, alert, now):
    reasons = []
    if alert["report_required"]:
        reasons.append("new_or_escalated_alert")
    today = now.astimezone(PKT).date().isoformat()
    if db["weather_reports"].find_one({"report_date": today}) is None:
        reasons.append("daily_report")
    if db["weather_reports"].find_one({"_id": hour}) is not None:
        reasons.append("existing_report")
    return reasons


def report_route(state):
    return "weather_report" if state["report_reasons"] else END


def check_link(document, hour):
    if document["_id"] != hour or document["observation_time"] != hour:
        raise ValueError("Agent observation timestamp mismatch")


def build_graph(db, hour, progress, persist, save=False, use_llm=False,
                dispatch=False):
    def record(stage, **fields):
        progress.update(stage=stage, **fields)
        persist()

    def forecast_node(state):
        record("forecast")
        forecast, created = generate_forecast(
            db, save=save, observation_time=state["observation_time"]
        )
        check_link(forecast, hour)
        record("forecast", forecast_id=forecast["_id"],
               forecast_status="created" if created else "reused" if save else "preview")
        return {"forecast": forecast}

    def alert_node(state):
        record("alert")
        alert, created = generate_alert(db, state["forecast"], save=save,
                                        use_llm=use_llm)
        check_link(alert, hour)
        if alert["forecast_id"] != state["forecast"]["_id"]:
            raise ValueError("Alert forecast mismatch")
        record("alert", alert_id=alert["_id"],
               alert_status="created" if created else "reused" if save else "preview",
               alert_triggered=alert["alert_triggered"], severity=alert["severity"])
        return {"alert": alert}

    def drift_node(state):
        record("drift")
        drift, created = run_drift(db, hour, save=save)
        check_link(drift, hour)
        record("drift", drift_id=drift["_id"],
               drift_status="created" if created else "reused" if save else "preview",
               drift_decision=drift["decision"])
        if drift["decision"]["retraining_recommended"]:
            print("Persistent drift detected; check drift assessment and retraining status.")
            if save:
                db["drift_notifications"].update_one(
                    {"_id": hour},
                    {"$setOnInsert": {"observation_time": hour,
                                      "drift_id": hour,
                                      "created_at": utc_now(),
                                      "decision": drift["decision"]}},
                    upsert=True
                )
        record("retraining")
        if dispatch:
            request = handle_retraining(db, drift, save=True)
        else:
            request = db["retraining_requests"].find_one({"_id": hour})
            if request is None:
                request = handle_retraining(db, drift, save=False, token="")
        record("retraining", retraining_status=request["status"],
               dispatch_enabled=dispatch)
        reasons = report_reasons(db, hour, state["alert"], utc_now())
        record("report_decision", report_reasons=reasons,
               report_status="pending" if reasons else "skipped")
        return {"drift": drift, "retraining": request, "report_reasons": reasons}

    def report_node(state):
        record("weather_report")
        report, created = generate_report(db, state["forecast"], state["alert"],
                                          save=save, use_llm=use_llm)
        check_link(report, hour)
        if report["forecast_id"] != hour or report["alert_id"] != hour:
            raise ValueError("Report linkage mismatch")
        record("weather_report", report_id=report["_id"],
               report_status="created" if created else "reused" if save else "preview")
        return {"report": report}

    graph = StateGraph(AgentState)
    graph.add_node("forecast", forecast_node)
    graph.add_node("alert", alert_node)
    graph.add_node("drift", drift_node)
    graph.add_node("weather_report", report_node)
    graph.add_edge(START, "forecast")
    graph.add_edge("forecast", "alert")
    graph.add_edge("alert", "drift")
    graph.add_conditional_edges("drift", report_route,
                                {"weather_report": "weather_report", END: END})
    graph.add_edge("weather_report", END)
    return graph.compile()


def run_graph(db, hour, save=False, use_llm=False, dispatch=False):
    if not save and (use_llm or dispatch):
        raise ValueError("Dry run cannot use LLM calls or dispatch retraining")
    if hour.utcoffset() is None:
        raise ValueError("Observation time must be timezone-aware")
    hour = hour.astimezone(timezone.utc)
    if hour != hour.replace(minute=0, second=0, microsecond=0):
        raise ValueError("Observation time must be an exact UTC hour")
    if hour > completed_hour():
        raise ValueError("Observation hour is not completed")
    marker = db["pipeline_runs"].find_one({"hour": hour, "status": "success"})
    if marker is None:
        raise RuntimeError("Successful ingestion is required for this hour")

    progress = {"graph_version": GRAPH_VERSION, "observation_time": hour,
                "started_at": utc_now(), "status": "running", "stage": "start",
                "dispatch_enabled": dispatch}

    def persist():
        progress["updated_at"] = utc_now()
        if save:
            db["pipeline_runs"].update_one({"hour": hour},
                                           {"$set": {"agent_graph": progress}})
            db["forecasts"].update_one({"_id": hour},
                                       {"$set": {"graph_state": progress}})

    try:
        persist()
        graph = build_graph(db, hour, progress, persist, save=save,
                            use_llm=use_llm, dispatch=dispatch)
        state = graph.invoke({"observation_time": hour})
        progress.update(status="success", stage="complete", finished_at=utc_now())
        persist()
        return state, progress
    except Exception as error:
        progress.update(status="failed", error=type(error).__name__, finished_at=utc_now())
        try:
            persist()
        except Exception as log_error:
            print("Could not persist graph failure:", type(log_error).__name__)
        raise


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    parser.add_argument("--template-only", action="store_true")
    parser.add_argument("--dispatch", action="store_true")
    args = parser.parse_args()
    if args.dispatch and not args.apply:
        parser.error("--dispatch requires --apply")
    # Pin the hour returned by ingestion; never recalculate it between agents.
    hour = ingest_hour() if args.apply else completed_hour()
    client, db = connect()
    try:
        state, progress = run_graph(db, hour, save=args.apply,
                                    use_llm=args.apply and not args.template_only,
                                    dispatch=args.dispatch)
        print("\n===== LANGGRAPH EXECUTION =====")
        pprint(progress)
        print("\n===== FORECAST SUMMARY =====")
        pprint(state["forecast"]["summary"])
        if args.dry_run:
            print("Dry run: no records written, no LLM calls, no workflow dispatched")
        elif not args.dispatch:
            print("Graph state saved; automatic dispatch disabled for this run")
    finally:
        client.close()


if __name__ == "__main__":
    main()
