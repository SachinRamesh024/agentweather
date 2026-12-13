import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.errors import PyMongoError

from data import (METRICS, TARGETS, PKT, aqi_category, direction, fmt, freshness,
                  local_time, timestamp, number, recent, active_metadata, raw_frame,
                  hourly_frame, recent_importance, model_rows, matching_explanation)

from ui import CSS, header, section, current_cards, forecast_cards, status_line, advisory, report_card, stat_cards, agent_cards, footer

st.set_page_config(page_title='AgentWeather | Hyderabad', layout='wide', initial_sidebar_state='collapsed')
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / '.env', override=False)
BLUE = '#2563c9'
ORANGE = '#c05a24'
TEAL = '#087f75'
VIOLET = '#7651ba'


@st.cache_resource
def connection():
    try:
        uri = st.secrets.get('MONGODB_URI')
        name = st.secrets.get('MONGODB_DB')
    except Exception:
        uri, name = None, None
    uri = uri or os.getenv('DASHBOARD_MONGODB_URI') or os.getenv('MONGODB_URI')
    name = name or os.getenv('MONGODB_DB', 'agentweather')
    if not uri:
        raise ValueError('Missing database configuration')
    return MongoClient(uri, tz_aware=True, serverSelectionTimeoutMS=10000,
                       connectTimeoutMS=10000, socketTimeoutMS=30000, maxPoolSize=5)[name]


@st.cache_data(ttl=60, show_spinner=False)
def fetch(collection, limit=1, query=None):
    return recent(connection(), collection, limit, query)


@st.cache_data(ttl=120, show_spinner=False)
def models():
    return active_metadata(connection())


@st.cache_data(ttl=900, show_spinner=False)
def historical():
    return raw_frame(recent(connection(), 'raw_observations', 20000))


def first(collection, query=None):
    rows = fetch(collection, 1, query)
    return rows[0] if rows else {}


def table(rows):
    if not rows:
        st.caption('No records available.')
        return
    frame = pd.DataFrame(rows)
    for col in frame.select_dtypes(include='number'):
        frame[col] = frame[col].round(4)
    st.dataframe(frame, hide_index=True, width='stretch')


def chart(fig, height=300):
    fig.update_layout(template='plotly_white', height=height,
                      paper_bgcolor='white', plot_bgcolor='white',
                      margin=dict(l=26, r=38, t=40, b=28),
                      font=dict(family='Segoe UI, Arial, sans-serif', size=15, color='#34413d'),
                      legend=dict(orientation='h', y=1.08, x=0),
                      hoverlabel=dict(namelength=-1))
    fig.update_xaxes(automargin=True, gridcolor='#e9e8e2', zerolinecolor='#d8d9d2')
    fig.update_yaxes(automargin=True, gridcolor='#e9e8e2', zerolinecolor='#d8d9d2')
    st.plotly_chart(fig, width='stretch', theme=None, config={'displaylogo': False, 'responsive': True})


def html(content):
    st.markdown(content, unsafe_allow_html=True)


def overview():
    raw = first('raw_observations')
    forecast = first('forecasts', {'graph_state.status': 'success'})
    pipeline = first('pipeline_runs')
    html(section('Current conditions', 'Observed: ' + local_time(raw.get('time'))))
    if raw:
        status = freshness(raw.get('time'))
        html(status_line(status, 'Recent observation' if status == 'Recent' else f'{status} · Latest available observation may be outdated.'))
        html(current_cards(raw))
    else:
        st.info('No observations have been stored yet.')
    html(section('24-hour forecast', 'Valid for: ' + local_time(forecast.get('forecast_time'))))
    if forecast:
        status = freshness(forecast.get('observation_time'), forecast.get('forecast_time'))
        if status != 'Recent':
            html(status_line(status, f'{status} · Last completed forecast, not a new prediction.'))
        summary = forecast.get('summary', {})
        html(forecast_cards(summary))
        st.caption('Forecast for the target hour, 24 hours after observation. Precipitation is the amount for that hour.')
        with st.expander('Forecast timing and rain details'):
            st.write(f"Observed: {local_time(forecast.get('observation_time'))} · Issued: {local_time(forecast.get('issued_at'))}")
            st.write(f"Rain score: {fmt(summary.get('rain_score'), 3)} · Decision threshold: {fmt(summary.get('rain_threshold'), 3)}")
            st.caption('The score is not a calibrated probability.')
            st.caption(f"Rain window: {local_time(forecast.get('rain_window_start'))} to {local_time(forecast.get('rain_window_end'))}")
        alert = first('alerts', {'forecast_id': forecast['_id']})
        if alert:
            html(section('Weather advisories'))
            html(advisory(alert, forecast))
        else:
            st.info('No alert assessment is available for this forecast.')
    else:
        st.info('No completed agent forecast is available.')
    html(section('Latest weather report'))
    report = first('weather_reports')
    if report:
        target = timestamp(report.get('forecast_time'))
        if target is not None and target <= pd.Timestamp.now(tz='UTC'):
            st.warning('This report refers to a past forecast target.')
        elif forecast and report.get('forecast_id') != forecast.get('_id'):
            st.info('This bulletin covers an earlier forecast than the cards above.')
        html(report_card(report))
    else:
        st.info('No weather report has been generated yet.')
    if pipeline:
        with st.expander('Data pipeline status'):
            st.write(f"Latest ingestion: {local_time(pipeline.get('hour'))} · {pipeline.get('status', 'Unknown')}")


def analytics():
    html(section('Weather analytics'))
    frame = historical()
    if frame.empty:
        st.info('No historical observations available.')
        return
    a,b = st.columns([1,2])
    a.metric('Stored observations (latest 20,000 max)', f'{len(frame):,}')
    with b:
        st.write(f"**Data coverage**\n\n{local_time(frame.time.min())} to {local_time(frame.time.max())}")
        st.caption('Charts use stored observations without filling missing values.')
    left, right = st.columns([3, 2])
    key = left.selectbox('Metric', list(METRICS) + ['wind_direction_10m'], format_func=lambda k: METRICS[k][0] if k in METRICS else 'Wind direction')
    label, unit, _ = METRICS.get(key, ('Wind direction', '°', 0))
    days = right.segmented_control('Recent period', [7, 30, 90], default=7, format_func=lambda d: f'{d} days') or 7
    cutoff = frame.time.max() - pd.Timedelta(days=days)
    subset = frame.loc[frame.time >= cutoff].set_index('time').asfreq('h').reset_index()
    fig = go.Figure(go.Scatter(x=subset.time, y=subset[key], mode='lines' if key != 'wind_direction_10m' else 'markers', name='Observed', line=dict(color=BLUE), connectgaps=False))
    fig.update_yaxes(title_text=f'{label} ({unit})' if unit else label)
    fig.update_traces(line_width=3)
    if key == 'precipitation':
        fig.update_traces(fill='tozeroy', fillcolor='rgba(37,99,201,0.08)')
    if key == 'us_aqi':
        fig.add_hline(y=100, line_dash='dot', line_color='#c98937', annotation_text='AQI 100', annotation_position='top left')
        fig.add_hline(y=150, line_dash='dot', line_color='#bf4a4e', annotation_text='AQI 150', annotation_position='top left')
    chart(fig, 320)
    st.subheader('Historical forecast comparison')
    forecasts = fetch('forecasts', 168, {'graph_state.status': 'success'})
    if forecasts:
        points = pd.DataFrame([{'time': timestamp(f.get('forecast_time')), 'forecast': number(f.get('summary', {}).get(key))} for f in forecasts]).dropna(subset=['time'])
        if not points.empty:
            points['time'] = pd.to_datetime(points['time'], utc=True).dt.tz_convert(PKT)
            points = points.sort_values('time')
            actual = frame[['time', key]].merge(points[['time']], on='time')
            fig = go.Figure()
            fig.add_scatter(x=points.time, y=points.forecast, name='Issued forecast', mode='markers', marker=dict(color=BLUE, size=8))
            fig.add_scatter(x=actual.time, y=actual[key], name='Observed at target', mode='markers', marker=dict(color=TEAL, size=8, symbol='diamond'))
            fig.update_yaxes(title_text=label)
            chart(fig)
            st.caption('Each point is a separately issued 24-hour-ahead forecast, not a multi-step trajectory. Observations are shown only when available.')
    else:
        st.caption('No forecast history available.')
    left, right = st.columns(2)
    with left:
        st.subheader('Distribution')
        chart(px.histogram(frame, x=key, nbins=40, color_discrete_sequence=[VIOLET], labels={key: label}))
    with right:
        st.subheader('Typical hour of day (PKT)')
        if key == 'wind_direction_10m':
            st.caption('Direction is circular; an arithmetic mean in degrees would be misleading.')
            bins = (frame[key].dropna() % 360 // 45 * 45).value_counts().sort_index()
            chart(go.Figure(go.Bar(x=bins.index.astype(str), y=bins.values, marker_color=BLUE)))
        else:
            hourly = frame.groupby(frame.time.dt.hour)[key].mean()
            chart(go.Figure(go.Scatter(x=hourly.index, y=hourly.values, mode='lines+markers', line=dict(color=TEAL, width=3))))
    st.subheader('Correlation of weather and AQI')
    corr = frame[list(METRICS)].rename(columns={k:v[0] for k,v in METRICS.items()}).corr()
    fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1, colorscale='RdBu', reversescale=True, text=corr.round(2).values, texttemplate='%{text}'))
    chart(fig, 400)
    st.caption('Pearson correlation of scalar metrics; circular wind direction is excluded. Correlation does not establish causation.')
    with st.expander('Data coverage and descriptive statistics'):
        stats = frame[list(METRICS) + ['wind_direction_10m']].describe().T
        stats['missing'] = frame[stats.index].isna().sum()
        stats = stats.rename(index={k:v[0] for k,v in METRICS.items()})
        st.dataframe(stats.round(3), width='stretch')
        st.caption('Direction summary is descriptive only; arithmetic averages of degrees should not be interpreted as prevailing direction.')


def explanations():
    html(section('Understand the forecast'))
    docs = fetch('forecast_explanations', 168)
    if not docs:
        st.info('No saved SHAP explanations yet.')
        return
    latest = first('forecasts', {'graph_state.status': 'success'})
    if latest and docs[0].get('forecast_id') != latest.get('_id'):
        st.caption('The newest forecast does not yet have a saved explanation in this list. Showing previously explained forecasts.')
    controls = st.columns(2)
    index = controls[0].selectbox('Explained forecast (target time)', range(len(docs)), format_func=lambda i: local_time(docs[i].get('forecast_time')))
    doc = docs[index]
    forecast = first('forecasts', {'_id': doc.get('forecast_id')})
    if not forecast or not matching_explanation(doc, forecast):
        st.warning('The explanation could not be matched to its original forecast and model versions.')
        return
    available = [key for key in TARGETS if key in doc.get('results', {})]
    if not available:
        st.info('No explained targets in this record.')
        return
    target = controls[1].selectbox('Prediction output', available, format_func=lambda key: TARGETS[key])
    result = doc['results'][target]
    st.caption(f"Model: {result.get('family')} · Input: {local_time(doc.get('observation_time'))} · Explained: {local_time(doc.get('created_at'))}")
    html(stat_cards([('Reference prediction',fmt(result.get('base_value'),4),'neutral','layers','Earlier reference inputs'),('Issued prediction',fmt(result.get('prediction'),4),'blue','chart','Saved forecast output'),('Additivity residual',f"{result['additivity_residual']:.2e}" if number(result.get('additivity_residual')) is not None else '—','violet','check','SHAP reconstruction error')]))
    rows = sorted(result.get('contributions', []), key=lambda r: abs(r['shap_value']))
    st.subheader('What changed this prediction?')
    if rows:
        fig = go.Figure(go.Bar(x=[r['shap_value'] for r in rows], y=[r['group'] for r in rows], orientation='h', marker_color=[BLUE if r['shap_value'] >= 0 else ORANGE for r in rows]))
        fig.update_xaxes(title_text='Signed SHAP contribution')
        fig.add_vline(x=0, line_color='#64748b', line_width=1)
        fig.update_traces(texttemplate='%{x:+.3f}', textposition='outside', cliponaxis=False)
        chart(fig, 350)
        st.caption('Blue increases the prediction relative to the reference; orange decreases it. Contributions are grouped, not individual-feature effects.')
    st.info('SHAP explains changes from a reference prediction, not causal effects or forecast accuracy.')
    with st.expander('How this explanation was calculated'):
        st.write(f"Exact grouped SHAP uses {result.get('reference_count', '—')} earlier reference inputs from the captured 96-hour history. Model input lookback: {result.get('lookback_hours', '—')} hour(s).")
    if result.get('output_space') == 'rain_score':
        st.caption('Contributions are in uncalibrated rain-score units, not probability percentage points.')
    with st.expander('Feature groups and reference windows'):
        table([{'Group': r['group'], 'SHAP': r['shap_value'], 'Features': ', '.join(r.get('features', []))} for r in reversed(rows)])
        st.write([local_time(value) for value in result.get('reference_end_times', [])])
        st.caption(f"Model version: {result.get('model_version')}")
    st.subheader('Recent explanation summary')
    count, importance = recent_importance(docs, target, result.get('model_version'), doc.get('xai_version'))
    if importance:
        fig = px.bar(pd.DataFrame(importance).sort_values('Mean |SHAP|'), x='Mean |SHAP|', y='Group', orientation='h', color_discrete_sequence=[VIOLET])
        chart(fig, 340)
        st.caption(f'{count} distinct saved forecast(s), same model and explanation version, among the latest {len(docs)} records. This is not training-set global importance.')


def activity():
    html(section('Agent operations'))
    forecasts = fetch('forecasts', 168)
    if forecasts:
        latest = forecasts[0]
        state = latest.get('graph_state', {})
        st.caption(f"Latest graph input: {local_time(latest.get('observation_time'))} · Overall status: {state.get('status', 'Unavailable')}")
        html(agent_cards(state))
        with st.expander('Agent execution history', expanded=True):
            table([{'Observation (PKT)':local_time(f.get('observation_time')), 'Graph':f.get('graph_state',{}).get('status'),
                'Forecast':f.get('graph_state',{}).get('forecast_status'), 'Alert':f.get('graph_state',{}).get('alert_status'),
                'Drift':f.get('graph_state',{}).get('drift_status'), 'Report':f.get('graph_state',{}).get('report_status'),
                'Retraining':f.get('graph_state',{}).get('retraining_status')} for f in forecasts])
    st.subheader('Alert history')
    alerts = fetch('alerts', 168)
    table([{'Observation (PKT)':local_time(a.get('observation_time')), 'Severity':a.get('severity'), 'Triggered':a.get('alert_triggered'),
            'Hazards':', '.join(h.get('metric','') for h in a.get('hazards',[])), 'Events':', '.join(f"{e.get('metric')}: {e.get('event')}" for e in a.get('hazard_events',[])), 'Source':a.get('message_source')} for a in alerts])
    st.subheader('LLM calls and failures')
    calls = fetch('agent_call_logs', 200)
    if calls:
        failures = [r for r in calls if r.get('status') != 'success']
        latencies = [number(r.get('latency_ms')) for r in calls if r.get('status') == 'success']
        latencies = [v for v in latencies if v is not None]
        html(stat_cards([('Recent LLM calls',len(calls),'blue','layers','Up to 200 latest calls'),('Non-success calls',len(failures),'red' if failures else 'teal','alert','Provider or validation failures'),('Mean successful latency',fmt(sum(latencies)/len(latencies) if latencies else None,0,'ms'),'violet','clock','Successful calls only')]))
        st.progress((len(calls)-len(failures))/len(calls), text=f'{len(calls)-len(failures)} of {len(calls)} calls successful · {len(failures)} non-success')
        st.caption('Prompts, responses and raw errors are excluded from this public view.')
        only_failed = st.checkbox('Show non-success calls only', value=False)
        table([{'Time (PKT)':local_time(r.get('created_at')), 'Agent':r.get('agent'), 'Provider':r.get('provider'), 'Model':r.get('model'), 'Status':r.get('status'), 'HTTP status':r.get('http_status'), 'Latency (ms)':r.get('latency_ms')} for r in (failures if only_failed else calls)])
    else:
        st.caption('No LLM calls recorded.')
    with st.expander('Ingestion and explanation execution logs'):
        table([{'Hour (PKT)':local_time(r.get('hour')), 'Status':r.get('status'), 'Attempts':r.get('attempts'), 'Seconds':r.get('duration_seconds')} for r in fetch('pipeline_runs', 168)])
        table([{'Observation (PKT)':local_time(r.get('observation_time')), 'Status':r.get('status'), 'Attempts':r.get('attempts'), 'Seconds':r.get('duration_seconds'), 'Error type':r.get('error_type')} for r in fetch('xai_runs', 168)])


def monitoring():
    html(section('Model performance & drift'))
    records = models()
    regression, rain = model_rows(records)
    st.caption('Validation and test scores are historical evaluations, not live accuracy. Each target uses its own units.')
    if len(records) != 9:
        st.warning(f'{len(records)} of 9 expected active model records are available.')
    improvements = []
    for row in regression:
        baseline, selected = number(row.get('Baseline val RMSE')), number(row.get('Val RMSE'))
        if baseline is not None and baseline > 0 and selected is not None:
            improvements.append({'Target':row['Target'], 'RMSE reduction (%)':100*(baseline-selected)/baseline})
    html(stat_cards([('Active models',len(records),'blue','layers','Registered model outputs'),('Regression targets beating baseline',f"{sum(r['RMSE reduction (%)']>0 for r in improvements)}/{len(improvements)}" if improvements else '—','teal','chart','Validation RMSE'),('Rain validation F1',fmt(rain[0].get('Val F1'),3) if rain else '—','violet','check','Historical validation')]))
    if improvements:
        st.subheader('Validation RMSE reduction against persistence baseline')
        ordered = sorted(improvements, key=lambda r:r['RMSE reduction (%)'])
        fig = go.Figure(go.Bar(x=[r['RMSE reduction (%)'] for r in ordered], y=[r['Target'] for r in ordered], orientation='h', marker_color=[TEAL if r['RMSE reduction (%)']>=0 else ORANGE for r in ordered], texttemplate='%{x:.1f}%', textposition='outside', cliponaxis=False))
        fig.update_xaxes(title_text='Relative RMSE reduction (%)')
        chart(fig, 340)
        st.caption('Positive values indicate lower validation RMSE than the naive baseline. These are historical evaluation results, not prospective accuracy.')
    with st.expander('Active model evaluation and versions', expanded=True):
        table(regression)
        table(rain)
    with st.expander('Initial training experiment results'):
        path = ROOT / 'reports' / 'operational' / 'initial_evaluation.csv'
        if path.exists():
            st.caption('Initial operational training run, including candidate families and baseline. These are historical results, not necessarily the current active models.')
            st.dataframe(pd.read_csv(path), hide_index=True, width='stretch')
        else:
            st.caption('Initial evaluation file not available.')
    st.divider()
    st.subheader('Drift assessment')
    docs = fetch('drift_logs', 168)
    if docs:
        index = st.selectbox('Assessment time', range(len(docs)), format_func=lambda i: local_time(docs[i].get('observation_time')))
        doc = docs[index]
        decision = doc.get('decision', {})
        html(stat_cards([('Significant feature checks',doc.get('data_status_counts',{}).get('significant','—'),'amber','alert','All monitored features'),('Persistent eligible drift',decision.get('persistent_significant','—'),'amber','layers','Retraining trigger checks'),('Mature forecasts',doc.get('mature_forecasts','—'),'blue','clock','Targets reached')]))
        st.caption(f"Window: {local_time(doc.get('window_start'))} to {local_time(doc.get('window_end'))} · Decision: {decision.get('action','Unavailable')} · Retraining recommended: {decision.get('retraining_recommended','Unavailable')}")
        data = doc.get('data_results', [])
        eligible_only = st.toggle('Show trigger-eligible features only', value=True)
        scored = sorted([r for r in data if number(r.get('score')) is not None and (not eligible_only or r.get('trigger_eligible') is True)], key=lambda r:r['score'], reverse=True)[:12]
        st.caption('Top 12 PSI scores. Calendar and other non-trigger-eligible features remain available in the full table.')
        if scored:
            labels = [f"{r['metric']} ({str(r.get('reference_id',''))[:8]})" for r in reversed(scored)]
            fig = go.Figure(go.Bar(x=[r['score'] for r in reversed(scored)], y=labels, orientation='h', marker_color=[ORANGE if r.get('status')=='significant' else BLUE for r in reversed(scored)]))
            fig.update_xaxes(title_text='Population Stability Index (PSI)')
            fig.add_vline(x=.25, line_dash='dot', line_color='#b36a31')
            chart(fig, 400)
        with st.expander('All data drift metrics'):
            table([{'Feature':r.get('metric'), 'PSI':r.get('score'), 'Threshold':r.get('threshold'), 'Warning threshold':r.get('warning_threshold'), 'Status':r.get('status'), 'Trigger eligible':r.get('trigger_eligible'), 'Reference':r.get('reference_id')} for r in data])
        st.subheader('Model drift')
        table([{'Target':TARGETS.get(r.get('metric'),r.get('metric')), 'Method':r.get('method'), 'Recent score':r.get('score'), 'Validation score':r.get('reference_score'), 'Threshold':r.get('threshold'), 'Samples':r.get('sample_count'), 'Status':r.get('status')} for r in doc.get('model_results',[])])
        st.caption('Insufficient data means that model drift has not yet been established or ruled out. Missing scores are not zero.')
        with st.expander('Recent drift events'):
            table([{'Observation (PKT)':local_time(d.get('observation_time')), 'Significant checks':d.get('data_status_counts',{}).get('significant'), 'Persistent':d.get('decision',{}).get('persistent_significant'), 'Action':d.get('decision',{}).get('action')} for d in docs])
    else:
        st.info('No drift assessments available.')
    st.subheader('Retraining decisions')
    table([{'Assessment (PKT)':local_time(r.get('assessment_id')), 'Recommended':r.get('decision',{}).get('retraining_recommended'), 'Action':r.get('decision',{}).get('action'), 'Dispatch status':r.get('status'), 'Eligible targets':', '.join(r.get('eligible_targets',[]))} for r in fetch('retraining_requests', 168)])
    with st.expander('Recorded team drift notifications'):
        table([{'Observation (PKT)':local_time(r.get('observation_time')), 'Recorded (PKT)':local_time(r.get('created_at')), 'Action':r.get('decision',{}).get('action')} for r in fetch('drift_notifications', 168)])
        st.caption('These are database notification records; external delivery is not established by their presence.')


PAGES = (
    ('Overview', ':material/home:'),
    ('Forecasts & EDA', ':material/query_stats:'),
    ('Explainability', ':material/insights:'),
    ('Agent Activity', ':material/hub:'),
    ('Model Monitoring', ':material/monitor_heart:'),
)


def select_page(page):
    st.session_state['aw_page'] = page


def refresh_data():
    fetch.clear()
    models.clear()
    historical.clear()


def navigation():
    if st.session_state.get('aw_page') not in dict(PAGES):
        st.session_state['aw_page'] = 'Overview'
    active = st.session_state['aw_page']
    with st.container(key='aw_navigation'):
        columns = st.columns([1, 1.18, 1.08, 1.06, 1.18], gap='small')
        for index, ((label, symbol), column) in enumerate(zip(PAGES, columns)):
            with column:
                st.button(label, key=f'aw_nav_{index}', icon=symbol,
                          type='primary' if active == label else 'secondary',
                          width='stretch', on_click=select_page, args=(label,))
    return active


html(CSS)
with st.container(key='aw_topbar'):
    brand, refresh = st.columns([5, 1], vertical_alignment='center')
    with brand:
        html(header())
    with refresh:
        with st.container(key='aw_refresh'):
            st.button('Refresh', icon=':material/refresh:', width='stretch',
                      help='Reload the latest stored observations, forecasts and monitoring data.',
                      on_click=refresh_data)
page = navigation()
try:
    {'Overview': overview, 'Forecasts & EDA': analytics, 'Explainability': explanations,
     'Agent Activity': activity, 'Model Monitoring': monitoring}[page]()
except (PyMongoError, ValueError) as exc:
    st.error('Dashboard data could not be loaded. Check database configuration and connectivity, then refresh.')
    st.caption(f'Error category: {type(exc).__name__}')
except Exception as exc:
    st.error('This dashboard section could not be displayed. Please report the error category to the maintainer.')
    st.caption(f'Error category: {type(exc).__name__}')
html(footer())
