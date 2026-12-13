from html import escape

try:
    from .data import METRICS, aqi_category, direction, fmt, freshness, local_time, number
except ImportError:
    from data import METRICS, aqi_category, direction, fmt, freshness, local_time, number

CSS = '''
<style>
:root{--aw-ink:#222e2b;--aw-muted:#4c5954;--aw-blue:#1456b8;--aw-border:#e1e2da;--aw-font:'Segoe UI',system-ui,-apple-system,BlinkMacSystemFont,sans-serif;}
.stApp{background:#f6f5f1;color:var(--aw-ink);font-family:var(--aw-font);}
[data-testid="stAppViewContainer"] .block-container{max-width:1440px;padding:2.1rem 2.6rem 2.5rem;}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stVerticalBlock"]{gap:1rem;}
h1,h2,h3,h4,[data-testid="stMarkdownContainer"] p{font-family:var(--aw-font);}
h1,h2,h3{color:var(--aw-ink);letter-spacing:-.035em;}
h2{font-size:1.75rem!important;font-weight:750!important;padding-top:.45rem!important;}
h3{font-size:1.25rem!important;font-weight:700!important;}
[data-testid="stMarkdownContainer"] p{font-size:16px;line-height:1.65;color:#243b53;}
[data-testid="stCaptionContainer"] p,[data-testid="stCaptionContainer"]{font-size:15px!important;line-height:1.55!important;color:#344c65!important;opacity:1!important;}
[data-testid="stWidgetLabel"] p{font-size:15px!important;font-weight:650;color:#203a54;}
[data-testid="stMetric"]{background:#fff;border:1px solid var(--aw-border);border-radius:18px;padding:20px;min-height:118px;box-shadow:0 5px 18px #28392c0a;border-top:4px solid #3975d2;}
[data-testid="stMetricLabel"] p{font-size:15px!important;font-weight:650;color:#344c65;}
[data-testid="stMetricValue"]{font-size:1.95rem;font-weight:750;letter-spacing:-.045em;color:#173c68;}
[data-testid="stPlotlyChart"]{background:#fff;border:1px solid var(--aw-border);border-radius:20px;padding:12px;overflow:hidden;box-shadow:0 5px 18px #28392c0a;}
[data-testid="stDataFrame"]{border:1px solid var(--aw-border);border-radius:14px;overflow:hidden;}
[data-testid="stExpander"]{background:#fff;border-radius:14px;}
[data-testid="stButton"] button{background:#fff;border:1px solid #b6c9df;color:#164a91;border-radius:12px;font-weight:700;min-height:44px;}
[data-testid="stButton"] button:hover{background:#e0edff;color:#123f82;border-color:#6794d4;}
[data-testid="stSegmentedControl"] [role="group"],[data-testid="stButtonGroup"] [role="group"]{background:#fff;border:1px solid #d3dfed;border-radius:15px;padding:5px;gap:5px;}
[data-testid="stSegmentedControl"] button,[data-testid="stButtonGroup"] button{font-size:15px!important;font-weight:650!important;min-height:44px;border-radius:10px!important;}
[data-testid="stSegmentedControl"] button[aria-pressed="true"],[data-testid="stButtonGroup"] button[aria-pressed="true"]{background:#1456b8!important;color:white!important;border-color:#1456b8!important;}
.aw-header{display:flex;align-items:center;gap:14px;padding:5px 0;}
.aw-brandmark{width:55px;height:55px;display:grid;place-items:center;background:#284e43;color:white;border-radius:17px;flex:none;box-shadow:0 4px 12px #203a2c22;}
.aw-brand{font-size:32px;font-weight:780;letter-spacing:-1.5px;line-height:1.15;color:#222e2b;}
.aw-location{font-size:16px;color:#4c5954;margin-top:4px;font-weight:500;}
.aw-section{display:flex;justify-content:space-between;align-items:center;gap:12px;margin:15px 0 4px;flex-wrap:wrap;}
.aw-section h2{margin:0;padding:0!important;font-size:26px!important;}
.aw-meta{font-size:15px;color:#344c65;line-height:1.55;font-weight:500;}
.aw-eyebrow{font-size:15px;letter-spacing:0;font-weight:650;color:#3c6253;}
.aw-grid{display:grid;grid-template-columns:1.08fr 1fr;gap:18px;align-items:stretch;}
.aw-panel{background:#fff;border:1px solid var(--aw-border);border-radius:24px;padding:24px;box-shadow:0 8px 24px #28392c0d;min-width:0;}
.aw-panel-title{font-size:19px;font-weight:700;margin-bottom:16px;display:flex;align-items:center;gap:10px;}
.aw-weather-hero{position:relative;overflow:hidden;background:linear-gradient(125deg,#112f64 0%,#1b4f9e 56%,#176c9d 100%);color:#fff;border:0;isolation:isolate;}
.aw-weather-hero:before{content:'';position:absolute;z-index:-1;width:310px;height:310px;right:-115px;top:-145px;border:1px solid #ffffff38;border-radius:50%;box-shadow:0 0 0 35px #ffffff09,0 0 0 70px #ffffff08;}
.aw-weather-hero .aw-panel-title{color:#fff;}
.aw-temp-hero{display:flex;align-items:center;justify-content:space-between;gap:14px;margin:5px 0 22px;}
.aw-temp-number{font-size:clamp(48px,5vw,72px);line-height:1.05;letter-spacing:-4px;font-weight:720;font-variant-numeric:tabular-nums;}
.aw-temp-number small{font-size:29px;letter-spacing:-1px;font-weight:600;vertical-align:top;margin-left:4px;}
.aw-temp-label{font-size:16px;color:#e0efff;font-weight:500;margin-top:7px;}
.aw-temp-art{display:grid;place-items:center;width:100px;height:100px;background:#ffffff15;border:1px solid #ffffff35;border-radius:50%;color:#fbd27d;flex:none;}
.aw-weather-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;}
.aw-weather-cell{min-width:0;border-radius:14px;padding:13px;background:#ffffff13;border:1px solid #ffffff22;}
.aw-weather-cell .aw-label,.aw-weather-cell .aw-detail{color:#f0f6ff;}
.aw-weather-cell .aw-value{color:white;font-size:23px;}.aw-weather-cell .aw-value:empty{display:none;}
.aw-weather-cell .aw-icon{background:#ffffff18;color:#fff;width:31px;height:31px;}
.aw-weather-cell .aw-icon svg{width:19px;height:19px;}
.aw-aqi-top{display:flex;align-items:center;justify-content:space-between;gap:14px;}
.aw-aqi-num{font-size:72px;line-height:1;letter-spacing:-4px;font-weight:780;font-variant-numeric:tabular-nums;}
.aw-aqi-unit{font-size:15px;color:#344c65;font-weight:650;margin-top:6px;}
.aw-pill{font-size:15px;line-height:1.4;border-radius:10px;padding:8px 12px;font-weight:700;display:inline-block;max-width:100%;}
.aw-scale{position:relative;margin:24px 0 9px;height:11px;border-radius:6px;display:flex;}
.aw-scale span{flex:1;}.aw-scale span:first-child{border-radius:6px 0 0 6px;}.aw-scale span:nth-child(6){border-radius:0 6px 6px 0;}
.aw-scale i{position:absolute;top:-5px;height:21px;width:5px;border-radius:3px;background:#172b40;box-shadow:0 0 0 2px white;transform:translateX(-50%);}
.aw-scale-labels{display:flex;justify-content:space-between;gap:5px;font-size:13px;color:#344c65;font-weight:600;}
.aw-pollutants{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-top:10px;}
.aw-pollutant{background:#f4f4ef;border-radius:12px;padding:11px 12px;display:flex;flex-direction:column;gap:3px;font-size:14px;color:#344c65;}
.aw-pollutant b{font-size:20px;color:#142a40;font-variant-numeric:tabular-nums;}
.aw-icon{display:inline-grid;place-items:center;width:40px;height:40px;border-radius:12px;background:var(--tint,#e3edff);color:var(--accent,#1456b8);flex:none;}
.aw-label{font-size:15px;color:#304961;font-weight:650;display:flex;align-items:center;gap:8px;line-height:1.3;}
.aw-value{font-size:30px;font-weight:750;letter-spacing:-1px;line-height:1.2;margin-top:10px;font-variant-numeric:tabular-nums;overflow-wrap:anywhere;color:#142a40;}
.aw-detail{font-size:14px;color:#344c65;margin-top:7px;line-height:1.5;font-weight:500;}.aw-detail:empty{display:none;}
.aw-forecast{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:12px;}
.aw-tile{background:#fff;border:1px solid var(--aw-border);border-top:4px solid var(--accent,#1456b8);border-radius:17px;padding:16px 13px;min-width:0;box-shadow:0 5px 16px #28392c0a;}
.aw-tile .aw-label{flex-direction:column;align-items:flex-start;gap:10px;}.aw-tile .aw-value{font-size:27px;}.aw-tile .aw-pill{font-size:14px;padding:5px 8px;}
.aw-status{display:flex;align-items:center;gap:9px;padding:10px 14px;border-radius:12px;background:#e0f4ec;color:#165b42;font-size:15px;font-weight:650;margin:0;}
.aw-status.delayed{background:#fff0d4;color:#82450b;}.aw-status svg{flex:none;}
.aw-advisory{background:#fff;border:1px solid #f0d5a5;border-radius:20px;overflow:hidden;box-shadow:0 5px 18px #28392c0a;}
.aw-advisory-head{padding:19px 23px;background:#fff1d8;color:#7c430c;display:flex;align-items:flex-start;gap:13px;}
.aw-advisory-head .aw-icon{background:#ffdfaa;color:#884809;}.aw-advisory-head h3{color:inherit!important;margin:0!important;padding:0!important;font-size:21px!important;}
.aw-advisory-head .aw-meta{color:inherit;}.aw-advisory-body{padding:20px 23px;font-size:16px;line-height:1.65;}
.aw-advisory.clear{border-color:#b5dfcd;}.aw-advisory.clear .aw-advisory-head{background:#e1f4eb;color:#155a41;}.aw-advisory.clear .aw-icon{background:#c9eadb;color:#155a41;}
.aw-advisory.severe{border-color:#f1c2c2;}.aw-advisory.severe .aw-advisory-head{background:#fde8e8;color:#972b36;}.aw-advisory.severe .aw-icon{background:#f9cdd0;color:#972b36;}
.aw-audiences{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:13px;margin-top:15px;}
.aw-audience{background:#f5f4ee;border-radius:14px;padding:16px;font-size:16px;line-height:1.6;color:#203a54;}
.aw-audience b{display:flex;align-items:center;gap:8px;font-size:17px;margin-bottom:7px;color:#173e76;}
.aw-report{background:#fff;border:1px solid var(--aw-border);border-radius:22px;overflow:hidden;box-shadow:0 5px 18px #28392c0a;}
.aw-report-head{background:#efefe8;padding:24px 30px;border-bottom:1px solid #e2e3da;}.aw-report-head h3{font-size:clamp(24px,2.6vw,34px)!important;line-height:1.25!important;max-width:1000px;margin:8px 0 12px!important;padding:0!important;color:#263a32!important;}
.aw-report-body{max-width:950px;margin:0 auto;padding:25px 30px;}.aw-report p{font-family:var(--aw-font);font-size:17px!important;line-height:1.75!important;margin:0 0 15px;color:#243b53!important;}
.aw-report p:last-child{margin-bottom:0;}
.aw-stats{display:grid;grid-template-columns:repeat(var(--count,3),minmax(0,1fr));gap:14px;}
.aw-stat{background:#fff;border:1px solid var(--aw-border);border-radius:18px;padding:18px 20px;min-width:0;box-shadow:0 5px 18px #28392c0a;}
.aw-stat .aw-label{font-size:16px;}.aw-stat .aw-value{color:var(--accent);font-size:32px;}.aw-stat .aw-detail{font-size:15px;}
@media(max-width:760px){.aw-stats{grid-template-columns:repeat(2,minmax(0,1fr));}.aw-stat{padding:14px;}.aw-stat .aw-value{font-size:25px;}.aw-stat .aw-label{flex-wrap:wrap;}}
@media(max-width:1150px){.aw-forecast{grid-template-columns:repeat(3,minmax(0,1fr));}.aw-weather-grid{grid-template-columns:repeat(2,minmax(0,1fr));}}
@media(max-width:760px){[data-testid="stAppViewContainer"] .block-container{padding:2rem 1rem 1rem;}.aw-grid,.aw-audiences{grid-template-columns:1fr;}.aw-forecast{grid-template-columns:repeat(2,minmax(0,1fr));}.aw-panel{padding:19px;}.aw-brand{font-size:27px;}.aw-aqi-num{font-size:60px;}.aw-pollutants{grid-template-columns:repeat(2,minmax(0,1fr));}.aw-report-head,.aw-report-body{padding:20px;}.aw-scale-labels{font-size:12px;}.aw-location{font-size:14px;}}
@media(max-width:370px){.aw-temp-art{width:68px;height:68px;}.aw-tile .aw-value{font-size:23px;}.aw-scale-labels{font-size:11px;}}

/* Native Streamlit navigation: one persistent selected page, no radio controls. */
.st-key-aw_navigation{background:#24332f;border-radius:17px;padding:7px 9px;box-shadow:0 5px 14px #26382b17;margin:2px 0 7px;}
.st-key-aw_navigation [data-testid="stHorizontalBlock"]{gap:6px;align-items:stretch;}
.st-key-aw_navigation [data-testid="stButton"] button{min-height:53px;padding:10px 7px;white-space:normal;background:transparent;border:1px solid transparent;color:#e6ece7;border-radius:11px;font-weight:650;box-shadow:none;transition:background .15s ease,color .15s ease;}
.st-key-aw_navigation [data-testid="stButton"] button p{font-size:15px!important;line-height:1.25!important;color:inherit!important;font-weight:650!important;}
.st-key-aw_navigation [data-testid="stButton"] button:hover{background:#3a4c45;color:#fff;border-color:transparent;}
.st-key-aw_navigation [data-testid="stButton"] button[kind="primary"],.st-key-aw_navigation [data-testid="stButton"] button[data-testid="stBaseButton-primary"]{background:#f8f7f2;color:#233d32;border-color:#f8f7f2;box-shadow:0 2px 5px #0002;}
.st-key-aw_navigation [data-testid="stButton"] button:focus-visible,.st-key-aw_refresh [data-testid="stButton"] button:focus-visible{outline:3px solid #d4a45b;outline-offset:2px;}
.st-key-aw_refresh [data-testid="stButton"] button{background:#fff;color:#2b5043;border:1px solid #c9d1c7;border-radius:12px;min-height:46px;padding:8px 15px;box-shadow:0 2px 5px #26382b0b;}
.st-key-aw_refresh [data-testid="stButton"] button p{color:inherit!important;font-size:15px!important;font-weight:650;}
.st-key-aw_refresh [data-testid="stButton"] button:hover{background:#e7eee5;color:#21463a;border-color:#8fa598;}
.aw-footer{display:flex;justify-content:space-between;align-items:center;gap:12px 24px;flex-wrap:wrap;margin:26px 0 2px;padding:12px 0;color:#46544c;font-size:14px;line-height:1.55;}
.aw-footer a{color:#315e4d!important;text-decoration:none;font-weight:650;}.aw-footer a:hover{text-decoration:underline;}
.aw-footer-sources{display:flex;gap:7px;align-items:center;flex-wrap:wrap;}.aw-footer-note{max-width:440px;}
@media(max-width:900px){.st-key-aw_navigation [data-testid="stButton"] button p{font-size:14px!important;}}
@media(max-width:760px){.st-key-aw_navigation [data-testid="stHorizontalBlock"]{display:grid!important;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px!important;}.st-key-aw_navigation [data-testid="stColumn"]{width:100%!important;min-width:0!important;flex:unset!important;}.st-key-aw_navigation [data-testid="stColumn"]:last-child{grid-column:1/-1;}.st-key-aw_navigation [data-testid="stButton"] button{min-height:46px;}.st-key-aw_topbar [data-testid="stHorizontalBlock"]{flex-wrap:wrap;}.aw-footer{margin-top:14px;gap:6px;}}
@media(prefers-reduced-motion:reduce){.st-key-aw_navigation [data-testid="stButton"] button{transition:none;}}
</style>
'''

ICONS = {
 'brand':'<path d="M4 17h15a4 4 0 0 0 .4-8A6 6 0 0 0 8 8a4.5 4.5 0 0 0-4 9Z"/><path d="M4 21h11M18 21h2"/>',
 'us_aqi':'<path d="M3 8h12a3 3 0 1 0-3-3M3 12h16a3 3 0 1 1-3 3M3 16h7a3 3 0 1 1-3 3"/>',
 'temperature_2m':'<path d="M10 14V5a2 2 0 0 1 4 0v9a4 4 0 1 1-4 0Z"/><path d="M12 9v8"/>',
 'relative_humidity_2m':'<path d="M12 3C9 7 5 11 5 15a7 7 0 0 0 14 0c0-4-4-8-7-12Z"/><path d="M9 16a3 3 0 0 0 3 3"/>',
 'wind_speed_10m':'<path d="M3 8h12a3 3 0 1 0-3-3M3 12h16a3 3 0 1 1-3 3M3 16h7"/>',
 'uv_index':'<circle cx="12" cy="12" r="4"/><path d="M12 2v3m0 14v3M2 12h3m14 0h3M5 5l2 2m10 10 2 2M5 19l2-2M17 7l2-2"/>',
 'precipitation':'<path d="M4 14h15a4 4 0 0 0 0-8 6 6 0 0 0-11-1 4.5 4.5 0 0 0-4 9ZM8 17l-1 3m6-3-1 3m6-3-1 3"/>',
 'alert':'<path d="M12 3 2 20h20L12 3Z"/><path d="M12 9v4m0 3h.01"/>',
 'check':'<circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/>',
 'clock':'<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
 'people':'<circle cx="9" cy="7" r="3"/><path d="M3 20v-3a6 6 0 0 1 12 0v3M16 5a3 3 0 0 1 0 6m2 3a5 5 0 0 1 3 5"/>',
 'shield':'<path d="m12 3 8 3v6c0 5-4 8-8 10-4-2-8-5-8-10V6l8-3Z"/><path d="m8 12 3 3 5-6"/>',
 'compass':'<circle cx="12" cy="12" r="9"/><path d="m15.5 8.5-2 5-5 2 2-5 5-2Z"/>',
 'chart':'<path d="M4 4v16h16M8 15l4-5 4 2 4-6"/>',
 'layers':'<path d="m12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5M3 16l9 5 9-5"/>',
 'worker':'<path d="M3 16h18M5 16v-3a7 7 0 0 1 14 0v3M10 6v6m4-6v6M5 20h14"/>',
 'surface_pressure':'<path d="M4 18a9 9 0 1 1 16 0M12 12l4-4M7 18h10"/><circle cx="12" cy="12" r="1"/>',
}

def e(value):
    return escape(str(value), quote=True)


def icon(key, size=19):
    return f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{ICONS[key]}</svg>'


def header():
    return f'<div class="aw-header"><div class="aw-brandmark">{icon("brand",29)}</div><div><div class="aw-brand">AgentWeather</div><div class="aw-location">Hyderabad, Sindh, Pakistan</div></div></div>'


def footer():
    return ('<footer class="aw-footer"><div class="aw-footer-sources">'
            '<span>Data from</span> <a href="https://open-meteo.com/" target="_blank" rel="noopener noreferrer">Open-Meteo</a>'
            '<span>and</span> <a href="https://openweathermap.org/" target="_blank" rel="noopener noreferrer">OpenWeather</a>'
            '<span>· PKT (UTC+5)</span></div>'
            '<div class="aw-footer-note">Experimental forecasts, not official weather warnings.</div></footer>')


def section(title, meta=''):
    return f'<div class="aw-section"><h2>{e(title)}</h2><div class="aw-meta">{e(meta)}</div></div>'


AQI_COLORS = [('#26945b','#e3f5e9','#17683d'),('#e3bb32','#fff4c9','#755900'),('#e88935','#ffebd8','#88450d'),('#d34a4f','#fce4e4','#9b2631'),('#9256a6','#f1e4f5','#713585'),('#7b2945','#f4e1e8','#74233d')]
AQI_LIMITS = [0,50,100,150,200,300,500]

def aqi_style(value):
    v = number(value)
    if v is None:
        return ('#64748b','#e8eef4','#40556b'), None
    idx = next((i for i,limit in enumerate(AQI_LIMITS[1:]) if v <= limit),5)
    lower,upper = AQI_LIMITS[idx:idx+2]
    pos = (idx + min(1,max(0,(v-lower)/(upper-lower))))/6*100
    return AQI_COLORS[idx],pos


def aqi_pill(value):
    (_,bg,fg),_ = aqi_style(value)
    return f'<span class="aw-pill" style="background:{bg};color:{fg}">{e(aqi_category(value))}</span>'


PALETTE = {
    'us_aqi': ('#a64d19','#ffead8'),
    'temperature_2m': ('#b84c25','#ffe8d9'),
    'relative_humidity_2m': ('#1267b6','#e0efff'),
    'wind_speed_10m': ('#08766d','#d9f4ed'),
    'uv_index': ('#92540a','#fff0c5'),
    'precipitation': ('#5654b5','#eeebff'),
    'surface_pressure': ('#7548a1','#f0e6fa'),
}


def cell(key, summary, tile=False, forecast=False):
    label,unit,digits = METRICS.get(key,('Pressure','hPa',1))
    if key == 'us_aqi': label='US AQI'
    value = fmt(summary.get(key),digits,unit)
    accent,tint = PALETTE[key]
    detail = ''
    if key == 'us_aqi':
        (_,tint,accent),_ = aqi_style(summary.get(key))
        detail=aqi_pill(summary.get(key))
    elif key == 'wind_speed_10m' and forecast: detail=e(direction(summary.get('wind_direction_10m')))
    elif key == 'precipitation' and forecast:
        rain=summary.get('rain_predicted')
        detail=e('No rain predicted' if rain is False else 'Rain predicted' if rain is True else 'Rain classification unavailable')
    return f'<div class="{"aw-tile" if tile else "aw-weather-cell"}" style="--accent:{accent};--tint:{tint}"><div class="aw-label"><span class="aw-icon">{icon(key,24)}</span>{e(label)}</div><div class="aw-value">{e(value)}</div><div class="aw-detail">{detail}</div></div>'


def current_cards(raw):
    aqi=raw.get('us_aqi')
    (_,_,fg),pos=aqi_style(aqi)
    scale=''.join(f'<span style="background:{c[0]}"></span>' for c in AQI_COLORS)
    marker='' if pos is None else f'<i style="left:{pos:.2f}%"></i>'
    pollutants=[('PM2.5','pm2_5'),('PM10','pm10'),('CO','carbon_monoxide'),('NO₂','nitrogen_dioxide'),('SO₂','sulphur_dioxide'),('O₃','ozone')]
    pol=''.join(f'<div class="aw-pollutant"><span>{label}</span><b>{e(fmt(raw.get(key),1))}</b></div>' for label,key in pollutants)
    weather=''.join(cell(key,raw) for key in ['relative_humidity_2m','wind_speed_10m','uv_index','precipitation','surface_pressure'])
    weather += f'<div class="aw-weather-cell"><div class="aw-label"><span class="aw-icon">{icon("compass",24)}</span>Wind direction</div><div class="aw-value">{e(direction(raw.get("wind_direction_10m")))}</div></div>'
    temp=fmt(raw.get('temperature_2m'),1)
    return f'''<div class="aw-grid"><div class="aw-panel aw-weather-hero"><div class="aw-panel-title">{icon('brand',26)} Weather conditions</div><div class="aw-temp-hero"><div><div class="aw-temp-number" aria-label="{e(fmt(raw.get('temperature_2m'),1,'°C'))}">{e(temp)}<small>{'°C' if number(raw.get('temperature_2m')) is not None else ''}</small></div><div class="aw-temp-label">Temperature</div></div><div class="aw-temp-art">{icon('temperature_2m',64)}</div></div><div class="aw-weather-grid">{weather}</div></div><div class="aw-panel"><div class="aw-panel-title"><span class="aw-icon" style="--accent:#a64d19;--tint:#ffead8">{icon('us_aqi',24)}</span> Air quality</div><div class="aw-aqi-top"><div><div class="aw-aqi-num" style="color:{fg}">{e(fmt(aqi,0))}</div><div class="aw-aqi-unit">US AQI</div></div>{aqi_pill(aqi)}</div><div class="aw-scale" aria-label="AQI category scale">{scale}{marker}</div><div class="aw-scale-labels"><span>Good</span><span>Moderate</span><span>USG</span><span>Unhealthy</span><span>Very unhealthy</span><span>Hazardous</span></div><div class="aw-meta" style="margin-top:20px;font-weight:650">Pollutants (µg/m³)</div><div class="aw-pollutants">{pol}</div></div></div>'''


def forecast_cards(summary):
    return '<div class="aw-forecast">'+''.join(cell(key,summary,tile=True,forecast=True) for key in METRICS)+'</div>'


def status_line(status, text):
    return f'<div class="aw-status {"delayed" if status != "Recent" else ""}">{icon("check" if status == "Recent" else "clock",21)}{e(text)}</div>'


def advisory(alert, forecast):
    severity=str(alert.get('severity','Unknown')).title()
    triggered=alert.get('alert_triggered')
    count=alert.get('hazard_count',0)
    heading=f'{severity} · {count} forecast hazard{"" if count == 1 else "s"}' if triggered is True else 'No configured hazard threshold crossed' if triggered is False else 'Assessment status unavailable'
    status=freshness(forecast.get('observation_time'),forecast.get('forecast_time'))
    note='Delayed or expired forecast — not a current warning.' if status!='Recent' else 'Experimental assessment, not an official warning.'
    hazards=''.join(f'<div><strong>{e(h.get("message","Hazard detected"))}</strong></div>' for h in alert.get('hazards',[]))
    audiences=''.join(f'<div class="aw-audience"><b>{icon(symbol,22)}{label}</b>{e(alert.get("messages",{}).get(key,"Unavailable"))}</div>' for key,label,symbol in [('general_public','General public','people'),('sensitive_groups','Sensitive groups','shield'),('outdoor_workers','Outdoor workers','worker')]) if triggered is True else ''
    cls='clear' if triggered is False else 'severe' if severity.lower() in ('warning','severe') else ''
    return f'<div class="aw-advisory {cls}"><div class="aw-advisory-head"><span class="aw-icon">{icon("check" if triggered is False else "alert",26)}</span><div><h3>{e(heading)}</h3><div class="aw-meta">Target: {e(local_time(alert.get("forecast_time")))} · {e(note)}</div></div></div><div class="aw-advisory-body">{hazards}<div class="aw-audiences">{audiences}</div><div class="aw-meta" style="margin-top:12px">Message source: {e(alert.get("message_source","Unknown"))}</div></div></div>'


def report_card(report):
    body=''.join(f'<p>{e(p)}</p>' for p in str(report.get('body','Report body unavailable.')).split('\n') if p.strip())
    return f'<article class="aw-report"><div class="aw-report-head"><div class="aw-eyebrow">Weather bulletin</div><h3>{e(report.get("headline","Weather report"))}</h3><div class="aw-meta">Published {e(local_time(report.get("created_at")))} · Target {e(local_time(report.get("forecast_time")))} · {e(report.get("message_source","Unknown"))}</div></div><div class="aw-report-body">{body}</div></article>'


STAT_COLORS = {'blue':('#1456b8','#e0edff'),'teal':('#08766d','#d9f4ed'),'amber':('#92540a','#fff0c5'),'red':('#a52d3c','#fce4e7'),'violet':('#6545a9','#eeebff'),'neutral':('#344c65','#e7eef6')}


def stat_cards(items):
    cards=[]
    for label,value,tone,symbol,detail in items:
        accent,tint=STAT_COLORS.get(tone,STAT_COLORS['neutral'])
        cards.append(f'<div class="aw-stat" style="--accent:{accent};--tint:{tint}"><div class="aw-label"><span class="aw-icon">{icon(symbol,24)}</span>{e(label)}</div><div class="aw-value">{e(value)}</div><div class="aw-detail">{e(detail)}</div></div>')
    return f'<div class="aw-stats" style="--count:{len(cards)}">'+''.join(cards)+'</div>'


def agent_cards(state):
    items=[]
    for key,label,symbol in [('forecast_status','Forecast','chart'),('alert_status','Alert','alert'),('drift_status','Drift','layers'),('report_status','Weather report','brand')]:
        value=str(state.get(key,'Unavailable'))
        tone='teal' if value in ('created','reused','success') else 'red' if value in ('failed','error') else 'amber' if value in ('running','pending') else 'neutral'
        detail='Not required for this run' if value=='skipped' else 'Existing result reused' if value=='reused' else ''
        items.append((label,value.replace('_',' ').title(),tone,symbol,detail))
    return stat_cards(items)
