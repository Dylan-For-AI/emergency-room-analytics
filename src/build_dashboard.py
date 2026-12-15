from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "clean" / "er_clean.csv", parse_dates=["admission_datetime"])
model = json.loads((ROOT / "reports" / "model_summary.json").read_text(encoding="utf-8"))

def to_bool(v):
    if isinstance(v, (bool, np.bool_)): return bool(v)
    s = str(v).strip().lower()
    if s in ("true","1","yes","y"): return True
    if s in ("false","0","no","n"): return False
    return None

df["admitted_bool"] = df["admitted"].map(to_bool)
df["department"] = df["department"].fillna("No referral / Walk-in").astype(str)
df["time_slot"] = df["time_slot"].fillna("unknown").astype(str)
df["day_of_week"] = df["day_of_week"].fillna("Unknown").astype(str)

slot_order = ["night","morning","afternoon","evening"]
days_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]

def slice_stats(d):
    n = len(d)
    if n == 0: return {"visits":0,"wait_mean":0,"wait_p90":0,"cap60":0,"sat_mean":None,"sat_cov":0,"admitted_rate":0}
    sat = d["satisfaction"].dropna(); adm = d["admitted_bool"].dropna()
    return {"visits":int(n),"wait_mean":round(float(d["wait_time"].mean()),2),"wait_p90":round(float(d["wait_time"].quantile(0.90)),2),"cap60":round(float((d["wait_time"]==60).mean()),4),"sat_mean":round(float(sat.mean()),2) if len(sat) else None,"sat_cov":round(float(d["satisfaction"].notna().mean()),4),"admitted_rate":round(float(adm.mean()),4) if len(adm) else 0}

dept_rows = []
for dep, g in df.groupby("department"):
    if len(g) < 50: continue
    adm = g["admitted_bool"].dropna()
    dept_rows.append({"department":dep,"n":int(len(g)),"wait_mean":round(float(g["wait_time"].mean()),2),"wait_p90":round(float(g["wait_time"].quantile(0.90)),2),"cap60":round(float((g["wait_time"]==60).mean()),4),"admitted_rate":round(float(adm.mean()),4) if len(adm) else 0})
dept_rows.sort(key=lambda x: x["n"], reverse=True)
depts_list = [d["department"] for d in dept_rows]

slices = {}
for dep in ["ALL"] + depts_list:
    for sl in ["ALL"] + slot_order:
        sub = df
        if dep != "ALL": sub = sub[sub["department"] == dep]
        if sl != "ALL": sub = sub[sub["time_slot"] == sl]
        slices[dep + "||" + sl] = slice_stats(sub)

hourly = [{"hour":h,"visits":int(len(df[df["hour"]==h])),"wait_mean":round(float(df[df["hour"]==h]["wait_time"].mean()),2) if len(df[df["hour"]==h]) else 0} for h in range(24)]
daily = [{"day":d,"visits":int(len(df[df["day_of_week"]==d])),"wait_mean":round(float(df[df["day_of_week"]==d]["wait_time"].mean()),2),"wait_p90":round(float(df[df["day_of_week"]==d]["wait_time"].quantile(0.90)),2),"backlog_h":round(float(df[df["day_of_week"]==d]["wait_time"].sum()/60),1)} for d in days_order]

sat_df = df[df["satisfaction"].notna()].copy()
sat_bins = []
if len(sat_df):
    sat_df["wait_bin"] = pd.cut(sat_df["wait_time"], bins=[9,20,30,40,50,60], labels=["10-20","21-30","31-40","41-50","51-60"])
    for label, g in sat_df.groupby("wait_bin", observed=True):
        sat_bins.append({"label":str(label)+" min","count":int(len(g)),"mean":round(float(g["satisfaction"].mean()),2),"median":round(float(g["satisfaction"].median()),2)})
sat_corr = round(float(sat_df["wait_time"].corr(sat_df["satisfaction"], method="spearman")),4) if len(sat_df) > 2 else 0.0

equity_age = [{"group":label,"wait_mean":round(float(df[df["age_group"].astype(str)==label]["wait_time"].mean()),2) if len(df[df["age_group"].astype(str)==label]) else 0,"n":int(len(df[df["age_group"].astype(str)==label]))} for label in ["0-17","18-35","36-55","56-75","76+"]]

delta_rows = []
for dep in depts_list:
    base = slices[dep + "||ALL"]["wait_mean"]
    for s in slot_order:
        st = slices[dep + "||" + s]
        if st["visits"] >= 20:
            delta_rows.append({"delta":round(st["wait_mean"]-base,2),"department":dep,"time_slot":s,"wait_mean":st["wait_mean"],"n":st["visits"]})
delta_rows.sort(key=lambda x: x["delta"], reverse=True)
bottleneck = delta_rows[0] if delta_rows else None

abs_rows = []
for dep in depts_list:
    for s in slot_order:
        st = slices[dep + "||" + s]
        if st["visits"] >= 20:
            abs_rows.append({"wait_mean":st["wait_mean"],"department":dep,"time_slot":s,"n":st["visits"]})
abs_rows.sort(key=lambda x: x["wait_mean"], reverse=True)
top_abs = abs_rows[0] if abs_rows else None

derived = {
    "date_min": str(df["admission_datetime"].min().date()),
    "date_max": str(df["admission_datetime"].max().date()),
    "bottleneck": bottleneck,
    "top_abs": top_abs,
    "peak_volume_day": max(daily, key=lambda x: x["visits"])["day"],
    "peak_wait_day": max(daily, key=lambda x: x["wait_mean"])["day"],
    "peak_backlog_day": max(daily, key=lambda x: x["backlog_h"])["day"],
    "peak_wait_hour": int(max(hourly, key=lambda x: x["wait_mean"])["hour"]),
    "peak_volume_hour": int(max(hourly, key=lambda x: x["visits"])["hour"]),
}

payload = {"global":slices["ALL||ALL"],"depts_list":depts_list,"slot_order":slot_order,"days_order":days_order,"slices":slices,"hourly":hourly,"daily":daily,"sat_bins":sat_bins,"sat_corr":sat_corr,"dept_rows":dept_rows,"equity_age":equity_age,"derived":derived,"model":model}

html = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Emergency-Room-Pressure — ER Operations & AI Feasibility</title>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,400;0,9..144,600;0,9..144,700;1,9..144,600&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
:root{--paper:#F4F1EA;--card:#FBFAF6;--line:#DDD8CC;--ink:#1A1F1C;--muted:#6B7268;--green:#1F6F5C;--deep:#163F35;--oxide:#C8452D;--ochre:#C99A3F}
*{box-sizing:border-box}
html,body{margin:0;padding:0;background:var(--paper);color:var(--ink);font-family:Inter,system-ui,sans-serif;line-height:1.45;overflow-x:hidden}
.topbar{height:4px;width:100%;background:linear-gradient(90deg,var(--deep) 0 52%,var(--green) 52% 78%,var(--ochre) 78% 90%,var(--oxide) 90% 100%)}
.wrap{width:min(1240px,calc(100% - 48px));margin:0 auto;padding:0 0 56px}
header{display:flex;justify-content:space-between;align-items:flex-end;gap:26px;flex-wrap:wrap;padding:34px 0 22px;border-bottom:1px solid var(--line)}
.kicker{font-size:11px;letter-spacing:.16em;text-transform:uppercase;color:var(--green);font-weight:700;display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.kicker i{display:inline-block;width:26px;height:1px;background:var(--green)}
h1{font-family:Fraunces,Georgia,serif;font-weight:600;font-size:clamp(28px,4.3vw,54px);letter-spacing:-.02em;line-height:1.02;margin-top:12px}
h1 em{font-style:italic;color:var(--green)}
.sub{color:var(--muted);max-width:760px;margin-top:12px;font-size:14.5px}
.pills{display:flex;gap:8px;flex-wrap:wrap;margin-top:16px}
.pill{font-size:11.5px;color:var(--muted);border:1px solid var(--line);background:var(--card);padding:4px 10px;border-radius:999px}
.pill b{color:var(--ink);font-weight:600}
.filters{display:flex;gap:24px;align-items:flex-end}
.f{display:flex;flex-direction:column;gap:6px}
.f label{font-size:10px;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);font-weight:600}
.selwrap{position:relative}
.selwrap .caret{position:absolute;right:2px;bottom:9px;font-size:10px;color:var(--muted);pointer-events:none}
select{appearance:none;background:transparent;border:none;border-bottom:1px solid var(--ink);color:var(--ink);font-family:Fraunces,Georgia,serif;font-size:16px;font-weight:600;padding:2px 20px 6px 0;min-width:180px;cursor:pointer;outline:none}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:22px 0}
.kpi{background:var(--card);border:1px solid var(--line);border-top:2px solid var(--accent,var(--green));padding:16px 18px}
.kpi .lab{font-size:10.5px;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);font-weight:600}
.kpi .val{font-family:"JetBrains Mono",monospace;font-size:29px;font-weight:700;letter-spacing:-.02em;margin-top:8px}
.kpi .meta{font-size:12px;color:var(--muted);margin-top:4px}
.kpi .meta b{color:var(--ink);font-weight:600}
.grid{display:grid;grid-template-columns:1.25fr 1fr;gap:14px}
.card{background:var(--card);border:1px solid var(--line);padding:18px 20px}
.card h2{font-family:Fraunces,Georgia,serif;font-weight:600;font-size:19px;display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap}
.card h2 .q{font-family:"JetBrains Mono",monospace;font-size:11px;color:var(--green);letter-spacing:.08em;margin-right:8px}
.card h2 small{font-family:Inter,sans-serif;font-size:11px;color:var(--muted);font-weight:400}
.box{position:relative;height:310px;margin-top:16px}
.box.tall{height:340px}
.box.small{height:230px}
.full{grid-column:1 / -1}
.note{font-size:11px;color:var(--muted);margin-top:10px}
.brief{margin-top:18px;background:var(--deep);color:#EDE6DA;padding:26px 28px}
.brief h2{font-family:Fraunces,Georgia,serif;font-weight:600;font-size:22px;color:var(--paper)}
.brief ol{list-style:none;display:grid;grid-template-columns:1fr 1fr;gap:12px 28px;margin-top:16px}
.brief li{font-size:13.5px;line-height:1.55;color:#DCE5DF;padding-left:26px;position:relative}
.brief li::before{content:attr(data-n);position:absolute;left:0;top:1px;width:17px;height:17px;border:1px solid rgba(237,230,218,.3);border-radius:50%;display:grid;place-items:center;font-family:"JetBrains Mono",monospace;font-size:10px;color:var(--ochre)}
.brief b{color:var(--paper);font-weight:600}
.ai-panel{margin-top:14px;background:var(--card);border:1px solid var(--line);padding:20px 22px}
.ai-head{display:flex;justify-content:space-between;align-items:flex-start;gap:18px;flex-wrap:wrap}
.ai-title{font-family:Fraunces,Georgia,serif;font-weight:600;font-size:22px;line-height:1.15;margin:8px 0 0;max-width:820px}
.ai-title em{color:var(--oxide);font-style:italic}
.verdict{font-family:"JetBrains Mono",monospace;font-size:12px;font-weight:700;padding:8px 12px;border:1px solid var(--oxide);color:var(--oxide);background:rgba(200,69,45,.08);white-space:nowrap}
.ai-grid{display:grid;grid-template-columns:1.1fr 1fr 1fr;gap:14px;margin-top:16px}
.ai-box{background:rgba(255,255,255,.55);border:1px solid var(--line);padding:14px}
.mini-label{font-size:10px;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);font-weight:700}
.ai-target{font-size:13px;font-weight:600;margin-top:4px}
.metric-row{display:flex;gap:18px;flex-wrap:wrap;margin-top:12px}
.metric-label{display:block;font-size:10px;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);font-weight:600}
.metric-val{font-family:"JetBrains Mono",monospace;font-size:18px;font-weight:700}
.cand-head,.cand-row{display:grid;grid-template-columns:1.5fr .9fr .7fr .7fr;gap:6px;font-size:11px;padding:6px 0;border-bottom:1px dashed var(--line)}
.cand-head{color:var(--muted);text-transform:uppercase;letter-spacing:.08em;font-weight:700;border-bottom:1px solid var(--line)}
.cand-row.primary{font-weight:700}
.sim-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:10px}
.sim-field label{display:block;font-size:9.5px;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);font-weight:700;margin-bottom:3px}
.sim-field select{width:100%;border:1px solid var(--line);border-radius:2px;padding:6px 8px;font-family:Inter,sans-serif;font-size:12px;background:#fff}
.sim-result{display:flex;align-items:center;gap:12px;margin-top:14px;padding-top:12px;border-top:1px dashed var(--line)}
.prob{font-family:"JetBrains Mono",monospace;font-size:32px;font-weight:700;color:var(--oxide)}
.prob small{display:block;font-family:Inter,sans-serif;font-size:9px;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);font-weight:700}
.bar-wrap{flex:1;height:9px;background:#E9E4D8;position:relative;overflow:hidden}
.bar-fill{height:100%;background:linear-gradient(90deg,var(--green),var(--ochre),var(--oxide));width:0%}
.tier{font-size:11px;font-weight:700;margin-left:6px}
.contrib{margin-top:10px;display:flex;flex-wrap:wrap;gap:5px}
.contrib span{font-size:10px;border:1px solid var(--line);padding:2px 6px;background:#fff}
.contrib span.pos{border-color:rgba(200,69,45,.4);color:var(--oxide)}
.contrib span.neg{border-color:rgba(31,111,92,.4);color:var(--green)}
.fair-row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;font-size:11.5px;padding:6px 0;border-bottom:1px dashed var(--line)}
.fair-row b{text-transform:capitalize}
.ai-list{margin:8px 0 0 16px;padding:0;font-size:11.5px;color:var(--ink)}
.ai-list li{margin:4px 0}
.ai-charts{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:14px}
.ai-chart-box{background:rgba(255,255,255,.55);border:1px solid var(--line);padding:14px}
footer{margin-top:18px;padding-top:14px;border-top:1px solid var(--line);color:var(--muted);font-size:12px;display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap}
@media(max-width:1000px){.kpis{grid-template-columns:repeat(2,1fr)}.grid{grid-template-columns:1fr}.brief ol{grid-template-columns:1fr}.ai-grid{grid-template-columns:1fr}.ai-charts{grid-template-columns:1fr}.sim-grid{grid-template-columns:1fr}.wrap{width:calc(100% - 28px)}}
</style>
</head>
<body>
<div class="topbar"></div>
<div class="wrap">
  <header>
    <div>
      <div class="kicker"><i></i>Emergency-Room-Pressure · ER Operations Intelligence</div>
      <h1>Emergency-Room-<em>Pressure</em></h1>
      <p class="sub">Where emergency congestion concentrates, when wait time coexists with satisfaction data, which flow bottlenecks to fix first — and an honest AI feasibility audit on arrival-time features.</p>
      <div class="pills">
        <span class="pill">Observation window <b id="p-window"></b></span>
        <span class="pill">Visits <b id="p-visits"></b></span>
        <span class="pill">Survey coverage <b id="p-sat"></b></span>
        <span class="pill">60-min cap <b id="p-cap"></b></span>
        <span class="pill">Admission split <b id="p-adm"></b></span>
        <span class="pill">Synthetic dataset · illustrative, not clinical</span>
      </div>
      <p class="note">Observation window = earliest and latest ER admission timestamps in this 9,216-visit synthetic dataset.</p>
    </div>
    <div class="filters">
      <div class="f"><label for="dept">Department</label><div class="selwrap"><select id="dept"><option value="ALL">All departments</option></select><span class="caret">▾</span></div></div>
      <div class="f"><label for="slot">Time slot</label><div class="selwrap"><select id="slot">
        <option value="ALL">All day</option>
        <option value="night">Night · 00–06</option>
        <option value="morning">Morning · 06–12</option>
        <option value="afternoon">Afternoon · 12–18</option>
        <option value="evening">Evening · 18–00</option>
      </select><span class="caret">▾</span></div></div>
    </div>
  </header>

  <section class="kpis">
    <div class="kpi" style="--accent:var(--green)"><div class="lab">Mean wait</div><div class="val" id="k-wait">—</div><div class="meta">P90 <b id="k-p90">—</b></div></div>
    <div class="kpi" style="--accent:var(--oxide)"><div class="lab">60-min cap rate</div><div class="val" id="k-cap">—</div><div class="meta">Visits at the ceiling</div></div>
    <div class="kpi" style="--accent:var(--green)"><div class="lab">Mean satisfaction</div><div class="val" id="k-sat">—</div><div class="meta">Survey coverage <b id="k-satcov">—</b></div></div>
    <div class="kpi" style="--accent:var(--ochre)"><div class="lab">Admission rate</div><div class="val" id="k-adm">—</div><div class="meta">Synthetic ~50/50 split — not a severity proxy</div></div>
  </section>

  <section class="grid">
    <div class="card"><h2><span><span class="q">Q1</span>Wait by department × time slot</span><small id="q1-note"></small></h2><div class="box tall"><canvas id="cHeat"></canvas></div></div>
    <div class="card"><h2><span><span class="q">Q2</span>Satisfaction vs wait time</span><small id="rho-note"></small></h2><div class="box tall"><canvas id="cSat"></canvas></div><p class="note" id="q2-caveat"></p></div>
    <div class="card"><h2><span><span class="q">Q3</span>Overload quadrant</span><small>bubble = volume · x = admission rate · color = % capped</small></h2><div class="box tall"><canvas id="cQuad"></canvas></div></div>
    <div class="card"><h2><span><span class="q">Q4</span>Predictable peaks</span><small>volume vs mean wait · all visits</small></h2><div class="box tall"><canvas id="cDay"></canvas></div></div>
    <div class="card full"><h2><span><span class="q">Q4</span>Hourly pressure</span><small>visits vs mean wait (min)</small></h2><div class="box"><canvas id="cHour"></canvas></div></div>
    <div class="card full"><h2><span><span class="q">Q5</span>Equity check — wait by age group</span><small>mean minutes</small></h2><div class="box"><canvas id="cEquity"></canvas></div></div>
  </section>

  <section class="ai-panel">
    <div class="ai-head">
      <div>
        <div class="kicker"><i></i>AI Engineer layer · feasibility audit</div>
        <h2 class="ai-title">Honest negative result: arrival-time features do <em>not</em> predict high wait in this synthetic dataset.</h2>
      </div>
      <div class="verdict" id="ai-verdict">—</div>
    </div>
    <div class="ai-grid">
      <div class="ai-box">
        <div class="mini-label">Primary target & metrics</div>
        <div class="ai-target" id="ai-target">—</div>
        <div class="metric-row">
          <div><span class="metric-label">5-fold CV ROC-AUC</span><span class="metric-val" id="ai-auc">—</span></div>
          <div><span class="metric-label">PR-AUC</span><span class="metric-val" id="ai-pr">—</span></div>
          <div><span class="metric-label">Brier</span><span class="metric-val" id="ai-brier">—</span></div>
        </div>
        <div id="ai-candidates" style="margin-top:12px"></div>
        <p class="note" id="ai-why"></p>
      </div>
      <div class="ai-box">
        <div class="mini-label">Illustrative risk simulator</div>
        <div class="sim-grid">
          <div class="sim-field"><label for="simDept">Department</label><select id="simDept"></select></div>
          <div class="sim-field"><label for="simSlot">Time slot</label><select id="simSlot"></select></div>
          <div class="sim-field"><label for="simAge">Age group</label><select id="simAge"></select></div>
          <div class="sim-field"><label for="simWeekend">Weekend</label><select id="simWeekend"><option value="False">No (weekday)</option><option value="True">Yes (weekend)</option></select></div>
        </div>
        <div class="sim-result">
          <div class="prob"><span id="ai-prob">—</span><small>predicted risk</small></div>
          <div class="bar-wrap"><div class="bar-fill" id="ai-bar"></div></div>
          <div class="tier" id="ai-tier"></div>
        </div>
        <div class="contrib" id="ai-contrib"></div>
        <p class="note" id="ai-disclaimer"></p>
      </div>
      <div class="ai-box">
        <div class="mini-label">Fairness / slice audit</div>
        <div id="ai-fairness"></div>
        <p class="note">Protected attributes (gender, race) are excluded from model features and audited post-hoc.</p>
        <div class="mini-label" style="margin-top:14px">What would make it useful</div>
        <ul class="ai-list"><li>Queue length at arrival</li><li>Triage acuity (ESI / vital signs)</li><li>Staffing & bay availability by hour</li><li>Real timestamps & arrival mode</li></ul>
      </div>
    </div>
    <div class="ai-charts">
      <div class="ai-chart-box"><div class="mini-label">Model drivers (log-odds, near zero)</div><div class="box small"><canvas id="cAiDrivers"></canvas></div></div>
      <div class="ai-chart-box"><div class="mini-label">Validation ROC (near diagonal)</div><div class="box small"><canvas id="cAiRoc"></canvas></div></div>
    </div>
  </section>

  <section class="brief">
    <h2>Decision brief — what I would tell an ER director</h2>
    <ol>
      <li data-n="1">Target the sharpest excess bottleneck first: <b id="b-bottle"></b> — relative to that department’s own baseline. Absolute peak: <b id="b-abs"></b>.</li>
      <li data-n="2">Treat satisfaction as a <b>governance red flag</b>: Spearman ρ = <b id="b-rho"></b> with ~73% missing — synthetic satisfaction is not a valid causal signal.</li>
      <li data-n="3">Admission is ~50/50 synthetic, so the overload quadrant cannot separate structural severity from flow bottlenecks yet; fix data quality first.</li>
      <li data-n="4">Plan around total backlog, not headcount alone: worst backlog day is <b id="b-backlog"></b>, peak wait hour is <b id="b-hour"></b>.</li>
      <li data-n="5">Use the AI layer as a <b>transparent baseline and feasibility audit</b>: logistic regression with odds ratios, CV, calibration and fairness slices — and report the near-chance AUC honestly.</li>
      <li data-n="6">Data governance: raise survey coverage above 50%, record raw waits beyond 60 min, and add real operational features (acuity, queue, staffing) before clinical use.</li>
    </ol>
  </section>

  <footer>
    <span>Emergency-Room-Pressure · Emergency Room Analytics · AI Engineer portfolio</span>
    <span>Python · pandas · NumPy IRLS · Chart.js · pytest · GitHub Actions · synthetic 9,216-visit dataset</span>
  </footer>
</div>

<script>
const DATA = __PAYLOAD__;
const MODEL = DATA.model;
Chart.defaults.color = '#6B7268'; Chart.defaults.font.family = 'Inter, system-ui, sans-serif'; Chart.defaults.font.size = 11;
Chart.defaults.borderColor = '#E7E2D6';
Chart.defaults.plugins.legend.labels.color = '#6B7268'; Chart.defaults.plugins.legend.labels.boxWidth = 10; Chart.defaults.plugins.legend.labels.boxHeight = 10;
Chart.defaults.plugins.tooltip.backgroundColor = '#1A1F1C'; Chart.defaults.plugins.tooltip.titleColor = '#F4F1EA'; Chart.defaults.plugins.tooltip.bodyColor = '#DCE5DF'; Chart.defaults.plugins.tooltip.borderColor = 'rgba(244,241,234,.25)'; Chart.defaults.plugins.tooltip.borderWidth = 1; Chart.defaults.plugins.tooltip.padding = 10;

const $ = id => document.getElementById(id);
const fmt = (v, d=1) => (v === null || v === undefined || Number.isNaN(Number(v))) ? '—' : Number(v).toFixed(d);
const SLOT_COLORS = {night:'#163F35', morning:'#1F6F5C', afternoon:'#C99A3F', evening:'#C8452D'};
const GRID = {color:'#E7E2D6'};

$('p-window').textContent = DATA.derived.date_min + ' → ' + DATA.derived.date_max;
$('p-visits').textContent = DATA.global.visits.toLocaleString();
$('p-sat').textContent = fmt(DATA.global.sat_cov * 100, 1) + '%';
$('p-cap').textContent = fmt(DATA.global.cap60 * 100, 1) + '%';
$('p-adm').textContent = fmt(DATA.global.admitted_rate * 100, 1) + '%';
$('b-rho').textContent = fmt(DATA.sat_corr, 3);
$('b-backlog').textContent = DATA.derived.peak_backlog_day;
$('b-hour').textContent = DATA.derived.peak_wait_hour + ':00';
const bn = DATA.derived.bottleneck;
if (bn) $('b-bottle').textContent = bn.department + ' / ' + bn.time_slot + ' (' + (bn.delta >= 0 ? '+' : '') + bn.delta + ' min vs own baseline)';
const ta = DATA.derived.top_abs;
if (ta) $('b-abs').textContent = ta.department + ' / ' + ta.time_slot + ' — ' + ta.wait_mean + ' min';
$('rho-note').textContent = 'Spearman ρ = ' + fmt(DATA.sat_corr, 3) + ' · answered sample only';
$('q2-caveat').textContent = 'Synthetic-data caveat: wait time and satisfaction are statistically independent here (~73% missing). Reported honestly.';

const deptSel = $('dept'), slotSel = $('slot');
DATA.depts_list.forEach(d => { const o = document.createElement('option'); o.value = d; o.textContent = d; deptSel.appendChild(o); });

function kpis(){
  const s = DATA.slices[deptSel.value + '||' + slotSel.value] || DATA.global;
  $('k-wait').textContent = fmt(s.wait_mean, 1) + ' min';
  $('k-p90').textContent = fmt(s.wait_p90, 1) + ' min';
  $('k-cap').textContent = fmt(s.cap60 * 100, 1) + '%';
  $('k-sat').textContent = s.sat_mean === null ? '—' : fmt(s.sat_mean, 2) + ' / 10';
  $('k-satcov').textContent = fmt(s.sat_cov * 100, 1) + '%';
  $('k-adm').textContent = fmt(s.admitted_rate * 100, 1) + '%';
}

function heatData(){
  const dep = deptSel.value, sl = slotSel.value;
  if (dep === 'ALL'){
    const top = DATA.dept_rows.slice(0, 8).map(d => d.department);
    const slots = sl === 'ALL' ? DATA.slot_order : [sl];
    return { labels: top, datasets: slots.map(s => ({ label: s, data: top.map(d => { const x = DATA.slices[d + '||' + s]; return x ? x.wait_mean : 0; }), backgroundColor: SLOT_COLORS[s], borderRadius: 2, maxBarThickness: 26 })) };
  }
  return { labels: DATA.slot_order, datasets: [{ label: dep, data: DATA.slot_order.map(s => { const x = DATA.slices[dep + '||' + s]; return x ? x.wait_mean : 0; }), backgroundColor: DATA.slot_order.map(s => SLOT_COLORS[s]), borderRadius: 2, maxBarThickness: 46 }] };
}

const heat = new Chart($('cHeat'), { type:'bar', data: heatData(), options:{ responsive:true, maintainAspectRatio:false, plugins:{ legend:{ position:'bottom' } }, scales:{ x:{ grid:{ display:false }, ticks:{ maxRotation:32, minRotation:28, autoSkip:false } }, y:{ beginAtZero:true, grid:GRID, title:{ display:true, text:'Mean wait (min)' } } } } });

new Chart($('cSat'), { type:'bar', data:{ labels: DATA.sat_bins.map(b => b.label), datasets:[{ data: DATA.sat_bins.map(b => b.mean), backgroundColor: DATA.sat_bins.map((b,i)=> i>=3 ? '#C8452D' : '#1F6F5C'), borderRadius:2, maxBarThickness:46 }] }, options:{ responsive:true, maintainAspectRatio:false, plugins:{ legend:{ display:false }, tooltip:{ callbacks:{ label: c => 'mean ' + c.parsed.y.toFixed(2) + ' · n=' + DATA.sat_bins[c.dataIndex].count } } }, scales:{ x:{ grid:{ display:false } }, y:{ min:0, max:10, grid:GRID, title:{ display:true, text:'Satisfaction (0–10)' } } } } });

const pts = DATA.dept_rows.map(d => ({ x: d.admitted_rate * 100, y: d.wait_mean, r: Math.min(20, 4 + Math.sqrt(d.n)/2.4), label: d.department, cap: d.cap60 * 100, n: d.n }));
new Chart($('cQuad'), { type:'bubble', data:{ datasets:[{ data: pts, backgroundColor: pts.map(p => p.cap > 20 ? 'rgba(200,69,45,.32)' : 'rgba(31,111,92,.28)'), borderColor: pts.map(p => p.cap > 20 ? '#C8452D' : '#1F6F5C'), borderWidth:1.5 }] }, options:{ responsive:true, maintainAspectRatio:false, plugins:{ legend:{ display:false }, tooltip:{ callbacks:{ label: c => c.raw.label + ' · adm ' + c.raw.x.toFixed(1) + '% · wait ' + c.raw.y.toFixed(1) + ' min · n=' + c.raw.n } } }, scales:{ x:{ grid:GRID, title:{ display:true, text:'Admission rate (%)' } }, y:{ grid:GRID, title:{ display:true, text:'Mean wait (min)' } } } } });

new Chart($('cDay'), { data:{ labels: DATA.daily.map(d=>d.day.slice(0,3)), datasets:[ { type:'bar', label:'Visits', data: DATA.daily.map(d=>d.visits), backgroundColor:'rgba(31,111,92,.22)', borderColor:'#1F6F5C', borderWidth:1, borderRadius:2, yAxisID:'y' }, { type:'line', label:'Mean wait', data: DATA.daily.map(d=>d.wait_mean), borderColor:'#C8452D', backgroundColor:'#C8452D', tension:.35, pointRadius:3, yAxisID:'y1' } ] }, options:{ responsive:true, maintainAspectRatio:false, plugins:{ legend:{ position:'bottom' } }, scales:{ y:{ position:'left', beginAtZero:true, grid:GRID, title:{ display:true, text:'Visits' } }, y1:{ position:'right', beginAtZero:true, grid:{ drawOnChartArea:false }, title:{ display:true, text:'Wait (min)' } }, x:{ grid:{ display:false } } } } });

new Chart($('cHour'), { data:{ labels: DATA.hourly.map(h=>h.hour+'h'), datasets:[ { type:'bar', label:'Visits', data: DATA.hourly.map(h=>h.visits), backgroundColor:'rgba(140,154,147,.38)', borderColor:'#8C9A93', borderWidth:1, borderRadius:2, yAxisID:'y' }, { type:'line', label:'Mean wait', data: DATA.hourly.map(h=>h.wait_mean), borderColor:'#C8452D', tension:.3, pointRadius:2, yAxisID:'y1' } ] }, options:{ responsive:true, maintainAspectRatio:false, plugins:{ legend:{ position:'bottom' } }, scales:{ y:{ position:'left', beginAtZero:true, grid:GRID, title:{ display:true, text:'Visits' } }, y1:{ position:'right', beginAtZero:true, grid:{ drawOnChartArea:false }, title:{ display:true, text:'Wait (min)' } }, x:{ grid:{ display:false } } } } });

new Chart($('cEquity'), { type:'bar', data:{ labels: DATA.equity_age.map(e=>e.group), datasets:[{ data: DATA.equity_age.map(e=>e.wait_mean), backgroundColor:['#163F35','#1F6F5C','#4E9C84','#C99A3F','#C8452D'], borderRadius:2, maxBarThickness:64 }] }, options:{ responsive:true, maintainAspectRatio:false, plugins:{ legend:{ display:false }, tooltip:{ callbacks:{ label: c => 'mean ' + c.parsed.y.toFixed(1) + ' min · n=' + DATA.equity_age[c.dataIndex].n } } }, scales:{ x:{ grid:{ display:false } }, y:{ beginAtZero:true, grid:GRID, title:{ display:true, text:'Mean wait (min)' } } } } });

// AI section
const m = MODEL.metrics;
const auc = m.cv_roc_auc_mean;
const verdictEl = $('ai-verdict');
if (auc < 0.55) verdictEl.textContent = 'Near chance · no arrival-time signal';
else if (auc < 0.65) verdictEl.textContent = 'Weak signal · not production-ready';
else verdictEl.textContent = 'Usable signal';
$('ai-target').textContent = MODEL.target_label + ' · positive rate ' + fmt(MODEL.positive_rate * 100, 1) + '%';
$('ai-auc').textContent = fmt(m.cv_roc_auc_mean, 4) + ' ± ' + fmt(m.cv_roc_auc_std, 4);
$('ai-pr').textContent = fmt(m.cv_pr_auc_mean, 3);
$('ai-brier').textContent = fmt(m.cv_brier_mean, 3);
$('ai-why').textContent = 'Both candidate targets (high-wait risk and admission risk) are near 0.50 AUC. This is a data-generation limitation, not a tuning failure. The right move: report the negative result and specify what data would make it useful.';

const candEl = $('ai-candidates');
candEl.innerHTML = '<div class="cand-head"><span>Candidate target</span><span>CV ROC-AUC</span><span>PR-AUC</span><span>Brier</span></div>';
Object.entries(MODEL.candidates).forEach(([k, v]) => {
  const row = document.createElement('div');
  row.className = 'cand-row' + (k === MODEL.primary_target ? ' primary' : '');
  row.innerHTML = '<span>' + v.label + '</span><span>' + v.cv_roc_auc_mean.toFixed(3) + ' ± ' + v.cv_roc_auc_std.toFixed(3) + '</span><span>' + v.cv_pr_auc_mean.toFixed(3) + '</span><span>' + v.cv_brier_mean.toFixed(3) + '</span>';
  candEl.appendChild(row);
});

const simDept = $('simDept'), simSlot = $('simSlot'), simAge = $('simAge'), simWeekend = $('simWeekend');
DATA.depts_list.forEach(d => { const o = document.createElement('option'); o.value = d; o.textContent = d; simDept.appendChild(o); });
['night','morning','afternoon','evening'].forEach(s => { const o = document.createElement('option'); o.value = s; o.textContent = s; simSlot.appendChild(o); });
['0-17','18-35','36-55','56-75','76+'].forEach(a => { const o = document.createElement('option'); o.value = a; o.textContent = a; simAge.appendChild(o); });
simSlot.value = 'morning'; simAge.value = '36-55';

function predictRisk(){
  const profile = { age_group: simAge.value, department: simDept.value, time_slot: simSlot.value, is_weekend: simWeekend.value };
  let logit = MODEL.intercept;
  const contribs = [];
  for (const [f, v] of Object.entries(profile)) {
    const w = (MODEL.weights[f] && MODEL.weights[f][v] !== undefined) ? MODEL.weights[f][v] : 0.0;
    logit += w;
    contribs.push({ label: f + ': ' + v, w: w });
  }
  const p = 1 / (1 + Math.exp(-logit));
  $('ai-prob').textContent = (p * 100).toFixed(1) + '%';
  $('ai-bar').style.width = Math.min(100, p * 100) + '%';
  const tier = p < 0.25 ? 'Low' : (p < 0.55 ? 'Moderate' : 'High');
  $('ai-tier').textContent = tier;
  $('ai-tier').style.color = tier === 'High' ? '#C8452D' : (tier === 'Moderate' ? '#C99A3F' : '#1F6F5C');
  contribs.sort((a,b) => Math.abs(b.w) - Math.abs(a.w));
  const el = $('ai-contrib');
  el.innerHTML = '';
  contribs.slice(0,4).forEach(c => {
    const span = document.createElement('span');
    span.className = c.w >= 0 ? 'pos' : 'neg';
    span.textContent = c.label + ' ' + (c.w >= 0 ? '+' : '') + c.w.toFixed(3) + ' logit';
    el.appendChild(span);
  });
}
['simDept','simSlot','simAge','simWeekend'].forEach(id => $(id).addEventListener('change', predictRisk));
predictRisk();
$('ai-disclaimer').textContent = 'Illustrative only — CV ROC-AUC ' + fmt(m.cv_roc_auc_mean, 3) + ' ≈ chance; coefficients are not clinically meaningful. Never use for clinical decisions.';

const fairEl = $('ai-fairness');
fairEl.innerHTML = '';
Object.entries(MODEL.fairness).forEach(([slice, info]) => {
  const row = document.createElement('div');
  row.className = 'fair-row';
  const gap = info.selection_rate_gap === null || info.selection_rate_gap === undefined ? 'n/a' : (info.selection_rate_gap * 100).toFixed(1) + ' pts';
  const rgap = info.recall_gap === null || info.recall_gap === undefined ? 'n/a' : (info.recall_gap * 100).toFixed(1) + ' pts';
  row.innerHTML = '<b>' + slice + '</b><span>selection gap ' + gap + '</span><span>recall gap ' + rgap + '</span>';
  fairEl.appendChild(row);
});

const drivers = MODEL.top_drivers.slice(0, 10).reverse();
new Chart($('cAiDrivers'), { type:'bar', data:{ labels: drivers.map(d => d.feature + ' · ' + d.level), datasets:[{ data: drivers.map(d => d.log_odds), backgroundColor: drivers.map(d => d.log_odds >= 0 ? '#C8452D' : '#1F6F5C'), borderRadius:2, maxBarThickness:20 }] }, options:{ indexAxis:'y', responsive:true, maintainAspectRatio:false, plugins:{ legend:{ display:false }, tooltip:{ callbacks:{ label: c => 'log-odds ' + c.parsed.x.toFixed(3) + ' · OR ' + Math.exp(c.parsed.x).toFixed(2) } } }, scales:{ x:{ grid:GRID, title:{ display:true, text:'Log-odds (near 0 = no signal)' } }, y:{ grid:{ display:false }, ticks:{ font:{ size:10 } } } } } });

const rocPts = (MODEL.roc_curve && MODEL.roc_curve.fpr) ? MODEL.roc_curve.fpr.map((x, i) => ({ x: x, y: MODEL.roc_curve.tpr[i] })) : [];
new Chart($('cAiRoc'), { type:'line', data:{ datasets:[ { label:'ROC (AUC ' + fmt(m.val_roc_auc, 3) + ')', data: rocPts, borderColor:'#1F6F5C', backgroundColor:'rgba(31,111,92,.08)', fill:true, tension:.15, pointRadius:0, borderWidth:2 }, { label:'chance', data:[{x:0,y:0},{x:1,y:1}], borderColor:'#8C9A93', borderDash:[5,4], pointRadius:0, borderWidth:1 } ] }, options:{ parsing:false, responsive:true, maintainAspectRatio:false, plugins:{ legend:{ position:'bottom' } }, scales:{ x:{ type:'linear', min:0, max:1, grid:GRID, title:{ display:true, text:'FPR' } }, y:{ min:0, max:1, grid:GRID, title:{ display:true, text:'TPR' } } } } });

function refresh(){
  const d = heatData();
  heat.data.labels = d.labels;
  heat.data.datasets = d.datasets;
  heat.update();
  $('q1-note').textContent = deptSel.value === 'ALL'
    ? (slotSel.value === 'ALL' ? 'mean minutes · top 8 departments' : 'mean minutes · ' + slotSel.value + ' only')
    : 'drill-down · ' + deptSel.value + ' across time slots';
  kpis();
}
deptSel.addEventListener('change', refresh);
slotSel.addEventListener('change', refresh);
kpis();
</script>
</body>
</html>
"""

html = html.replace("__PAYLOAD__", json.dumps(payload, ensure_ascii=False))
out = ROOT / "app" / "index.html"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(html, encoding="utf-8")
docs = ROOT / "docs"
docs.mkdir(parents=True, exist_ok=True)
(docs / "index.html").write_text(html, encoding="utf-8")
(docs / ".nojekyll").write_text("", encoding="utf-8")
print("Built dashboard -> app/index.html and docs/index.html")
