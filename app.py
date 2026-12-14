"""Drone Security Analyst — dashboard. Run: streamlit run app.py"""
from __future__ import annotations

import hashlib
import html
import time
from datetime import datetime, time as dtime, timedelta
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from dsa import DroneSecurityAgent, RuleConfig, list_scenarios, parse_feed_text
from dsa.llm import LLM
from dsa.models import FrameInput, SEVERITIES, Telemetry
from dsa.rules import RULE_CATALOG
from dsa.timeutil import TimeRange
from dsa.zones import ZONES, resolve_zone

st.set_page_config(page_title="Drone Security Analyst", page_icon="🛰️", layout="wide")

SEV_COLOR = {"critical": "#C4262E", "high": "#D9601A", "medium": "#C98A0B", "low": "#2F6FB5", "info": "#7A8794"}
INK, TEAL, GRID = "#15222E", "#0B6E6E", "#D5DBE2"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Familjen+Grotesk:wght@500;700&family=Public+Sans:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, .stDataFrame {{ font-family: 'Public Sans', sans-serif; }}
h1, h2, h3, .brand {{ font-family: 'Familjen Grotesk', sans-serif !important; letter-spacing: -0.01em; color: {INK}; }}
.block-container {{ padding-top: 1.6rem; max-width: 1280px; }}
.brief {{ background: {INK}; color: #F4F7F9; border-radius: 10px; padding: 18px 22px; margin: 4px 0 14px; }}
.brief .k {{ color: #8FB9B9; font-size: .82rem; margin-bottom: 4px; }}
.brief .s {{ font-family: 'Familjen Grotesk', sans-serif; font-size: 1.28rem; line-height: 1.4; }}
.kpi {{ background: #fff; border: 1px solid {GRID}; border-radius: 10px; padding: 12px 16px; }}
.kpi .n {{ font-family: 'Familjen Grotesk', sans-serif; font-size: 1.9rem; font-weight: 700; line-height: 1.1; }}
.kpi .l {{ color: #5B6B7A; font-size: .85rem; }}
.alert {{ background: #fff; border: 1px solid {GRID}; border-left: 6px solid var(--c); border-radius: 8px; padding: 10px 14px; margin-bottom: 8px; }}
.alert .t {{ font-weight: 600; }}
.alert .m {{ color: #5B6B7A; font-size: .86rem; margin-top: 2px; }}
.alert .r {{ font-size: .9rem; margin-top: 4px; }}
.chip {{ display:inline-block; background: var(--c); color:#fff; border-radius: 4px; padding: 1px 8px; font-size: .75rem; font-weight: 600; margin-right: 8px; }}
.cap {{ background:#fff; border:1px solid {GRID}; border-radius:8px; padding:12px 16px; font-size:1.02rem; }}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------------------------- helpers
def alert_card(a: dict) -> str:
    c = SEV_COLOR[a["severity"]]
    return (f'<div class="alert" style="--c:{c}"><div class="t"><span class="chip" style="--c:{c}">{a["severity"].upper()}</span>'
            f'{html.escape(a["message"])}</div><div class="m">{a["ts"][11:16]} · {html.escape(a["zone"])} · {html.escape(a["rule_id"])}'
            f' — {html.escape(a["reason"])}</div><div class="r">→ {html.escape(a["recommendation"])}</div></div>')


def kpi(col, n, label):
    col.markdown(f'<div class="kpi"><div class="n">{n}</div><div class="l">{label}</div></div>', unsafe_allow_html=True)


def alert_dict(a) -> dict:
    return {"severity": a.severity, "message": a.message, "ts": a.ts.isoformat(), "zone": a.zone, "rule_id": a.rule_id,
            "reason": a.reason, "recommendation": a.recommendation}


def df(rows, cols=None) -> pd.DataFrame:
    d = pd.DataFrame(rows)
    return d[cols] if (cols and not d.empty) else d


def property_map(drone=None, seen=(), alerted=(), track=(), height=330):
    zdf = pd.DataFrame([{"zone": z.name + (" ⚠" if z.restricted else ""), "key": z.name, "x": z.x, "y": z.y} for z in ZONES.values()])
    zdf["state"] = "quiet"
    zdf.loc[zdf.key.isin(seen), "state"] = "activity"
    zdf.loc[zdf.key.isin(alerted), "state"] = "alert"
    X = alt.X("x:Q", scale=alt.Scale(domain=[0, 100]), axis=None)
    Y = alt.Y("y:Q", scale=alt.Scale(domain=[100, 0]), axis=None)
    col = alt.Color("state:N", legend=alt.Legend(title=None, orient="bottom"),
                    scale=alt.Scale(domain=["quiet", "activity", "alert"], range=["#C9D1D9", TEAL, SEV_COLOR["critical"]]))
    layers = []
    pts = [(ZONES[z].x, ZONES[z].y) for z in track if z in ZONES]
    if len(pts) > 1:
        layers.append(alt.Chart(pd.DataFrame(pts, columns=["x", "y"]).assign(o=range(len(pts))))
                      .mark_line(color="#6B7C8C", strokeDash=[4, 4], opacity=.8).encode(X, Y, order="o:Q"))
    layers.append(alt.Chart(zdf).mark_circle(size=1100, opacity=.92).encode(X, Y, col, tooltip=["key", "state"]))
    layers.append(alt.Chart(zdf).mark_text(dy=30, fontSize=11, color=INK).encode(X, Y, text="zone:N"))
    if drone in ZONES:
        layers.append(alt.Chart(pd.DataFrame([{"x": ZONES[drone].x, "y": ZONES[drone].y, "n": "drone"}]))
                      .mark_point(shape="triangle-up", size=420, filled=True, color=INK, stroke="white", strokeWidth=2)
                      .encode(X, Y, tooltip=["n"]))
    return alt.layer(*layers).properties(height=height).configure_view(stroke=None)


# ---------------------------------------------------------------------------------------------- sidebar
SC = list_scenarios()
with st.sidebar:
    st.markdown('<div class="brand" style="font-size:1.4rem;font-weight:700">🛰️ Drone Security Analyst</div>', unsafe_allow_html=True)
    st.caption("Telemetry + video frames → objects, events, alerts, searchable index.")
    name = st.selectbox("Scenario", list(SC), format_func=lambda k: SC[k]["title"])
    st.caption(SC[name]["description"])
    up = st.file_uploader("…or upload your own feed (.txt)", type=["txt"])
    feed_text = up.getvalue().decode("utf-8") if up else SC[name]["text"]
    with st.expander("Edit the feed (re-runs the agent)"):
        feed_text = st.text_area("Feed", value=feed_text, height=240, key=f"feed_{name}_{bool(up)}")
    with st.expander("Rule settings"):
        c = RuleConfig()
        ns = st.slider("Night starts (hour)", 18, 23, c.night_start)
        ne = st.slider("Night ends (hour)", 3, 9, c.night_end)
        lm = st.slider("Loitering after (min)", 1, 15, int(c.loiter_minutes))
        pm = st.slider("Unattended object after (min)", 5, 30, int(c.package_minutes))
        gs = st.slider("Group alert size", 2, 6, c.group_size)
        bw = st.slider("Battery warning (%)", 20, 50, int(c.battery_warn))
        bc = st.slider("Battery critical (%)", 5, 25, int(c.battery_critical))
        cd = st.slider("Alert cooldown (min)", 1, 30, int(c.cooldown_min))
    with st.expander("AI model (optional)"):
        prov = st.selectbox("Provider", ["Auto", "Anthropic API", "Local Hugging Face", "Off"],
                            help="Auto uses ANTHROPIC_API_KEY or DSA_HF_MODEL if set. Off = template summary + rule-based answers.")
        key_in = st.text_input("Anthropic API key", type="password", help="Used only in this session; never stored.")
        if prov == "Local Hugging Face":
            st.caption("Needs `pip install transformers torch`; model from DSA_HF_MODEL (default google/flan-t5-base).")
    cfg = RuleConfig(night_start=ns, night_end=ne, loiter_minutes=lm, package_minutes=pm, group_size=gs,
                     battery_warn=bw, battery_critical=bc, cooldown_min=cd)

sig = (hashlib.md5(feed_text.encode()).hexdigest(), ns, ne, lm, pm, gs, bw, bc, cd)
if st.session_state.get("sig") != sig:
    agent = DroneSecurityAgent(cfg)
    agent.run(parse_feed_text(feed_text))
    st.session_state.update(sig=sig, agent=agent, chat=[], replay=0)
agent: DroneSecurityAgent = st.session_state.agent
agent.llm = LLM(api_key=key_in or None, provider={"Auto": "auto", "Anthropic API": "anthropic", "Local Hugging Face": "hf", "Off": "off"}[prov])
ix = agent.index
with st.sidebar:
    st.caption(f"Index: SQLite {'+ FTS5' if ix.fts else '(LIKE fallback)'} · LLM: "
               + ("connected" if agent.llm.available else "not configured (deterministic mode)"))
    if st.button("Reset to scenario", width="stretch"):
        st.session_state.pop("sig", None)
        st.rerun()

# ---------------------------------------------------------------------------------------------- header
counts = ix.counts()
alerts_all = ix.query_alerts()
n_hi = sum(1 for a in alerts_all if a["severity"] in ("high", "critical"))
bat = [t["battery_pct"] for t in ix.telemetry_series()]
st.markdown(f"# {SC[name]['title'] if not up else 'Uploaded feed'}")
summ, by_model = agent.summary_info()
badge = f"Video summary · written by {agent.llm.name}" if by_model else "Video summary · template-generated (add an AI model in the sidebar)"
st.markdown(f'<div class="brief"><div class="k">{html.escape(badge)}</div><div class="s">{html.escape(summ)}</div></div>',
            unsafe_allow_html=True)
k = st.columns(5)
kpi(k[0], counts["frames"], "frames indexed")
kpi(k[1], len([e for e in ix.entities() if e["obj_type"] not in ("structure",)]), "objects tracked")
kpi(k[2], len(alerts_all), "alerts raised")
kpi(k[3], n_hi, "high or critical")
kpi(k[4], f"{min(bat):.0f}%" if bat else "–", "lowest drone battery")
st.write("")

tabs = st.tabs(["Overview", "Live replay", "Alerts", "Logs", "Frame index", "Objects & memory", "Ask the agent", "Inject live data", "Design"])

# ---------------------------------------------------------------------------------------------- overview
with tabs[0]:
    l, r = st.columns([1, 1.15])
    with l:
        st.subheader("What to do first")
        recs = agent.recommendations()[:5]
        if not recs:
            st.success("No alerts — nothing to act on.")
        for x in recs:
            st.markdown(alert_card({"severity": x["severity"], "message": x["example"], "ts": f"0000-00-00T{x['first']}",
                                    "zone": f"{x['count']}× triggered", "rule_id": "action", "reason": f"First at {x['first']}",
                                    "recommendation": x["action"]}), unsafe_allow_html=True)
    with r:
        st.subheader("Property activity")
        det = df(ix.all_rows("detections"))
        zones_seen = set(det["zone"]) if not det.empty else set()
        st.altair_chart(property_map(seen=zones_seen, alerted={a["zone"] for a in alerts_all}), width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Detections by hour")
        if not det.empty:
            det["hour"] = det["ts"].str[11:13] + ":00"
            st.altair_chart(alt.Chart(det).mark_bar().encode(x=alt.X("hour:O", title=None), y=alt.Y("count():Q", title=None),
                            color=alt.Color("obj_type:N", title=None), tooltip=["hour", "obj_type", "count()"]).properties(height=240),
                            width="stretch")
    with c2:
        st.subheader("Alert timeline")
        if alerts_all:
            ad = df(alerts_all)
            ad["time"] = pd.to_datetime(ad["ts"])
            st.altair_chart(alt.Chart(ad).mark_circle(size=140).encode(
                x=alt.X("time:T", title=None), y=alt.Y("severity:N", sort=SEVERITIES[::-1], title=None),
                color=alt.Color("severity:N", legend=None, scale=alt.Scale(domain=list(SEV_COLOR), range=list(SEV_COLOR.values()))),
                tooltip=["message", "severity", "zone"]).properties(height=240), width="stretch")
        else:
            st.info("No alerts to plot.")
    tel = df(ix.telemetry_series())
    if not tel.empty:
        st.subheader("Drone telemetry")
        tel["time"] = pd.to_datetime(tel["ts"])
        m = tel.melt(id_vars=["time"], value_vars=["battery_pct", "altitude_m", "wind_ms"])
        st.altair_chart(alt.Chart(m).mark_line(point=True).encode(x=alt.X("time:T", title=None), y=alt.Y("value:Q", title=None),
                        color=alt.Color("variable:N", title=None), tooltip=["time", "variable", "value"])
                        .properties(height=200), width="stretch")

# ---------------------------------------------------------------------------------------------- replay
with tabs[1]:
    res = agent.results
    st.caption("Scrub through the feed as the agent saw it: each step is one telemetry sample or video frame.")
    cols = st.columns([4, 1, 1])
    idx = cols[0].slider("Timeline", 0, max(len(res) - 1, 0), min(st.session_state.get("replay", 0), max(len(res) - 1, 0)),
                         format="%d", key="replay_slider", label_visibility="collapsed")
    speed = cols[1].selectbox("Speed", [0.2, 0.5, 1.0], index=1, format_func=lambda s: f"{s}s/step", label_visibility="collapsed")
    play = cols[2].button("▶ Play from here", width="stretch")
    holder = st.empty()

    def render(i: int):
        r = res[i]
        upto = res[: i + 1]
        track, seen, alerted, bad = [], set(), set(), []
        drone = None
        for s in upto:
            if s.kind == "telemetry":
                z = resolve_zone(s.telemetry.location) or s.telemetry.location
                drone = z
                if not track or track[-1] != z:
                    track.append(z)
            for d in s.detections:
                seen.add(d.zone)
            for a in s.alerts:
                alerted.add(a.zone)
                bad.append(a)
        with holder.container():
            a, b = st.columns([1.1, 1])
            with a:
                if r.kind == "frame":
                    st.markdown(f'<div class="cap"><b>Frame {r.frame_id}</b><br>{html.escape(r.caption)}</div>', unsafe_allow_html=True)
                    for line in r.logs:
                        st.markdown(f"- {line}")
                else:
                    t = r.telemetry
                    st.markdown(f'<div class="cap"><b>Telemetry {r.ts:%H:%M}</b><br>{t.location} · {t.altitude_m:.0f} m · '
                                f'battery {t.battery_pct:.0f}% · wind {t.wind_ms:.0f} m/s · {t.status}</div>', unsafe_allow_html=True)
                if r.alerts:
                    st.markdown("**Raised now**")
                    for x in r.alerts:
                        st.markdown(alert_card(alert_dict(x)), unsafe_allow_html=True)
                st.caption(f"{len(bad)} alert(s) so far · {len(upto)}/{len(res)} steps")
            with b:
                st.altair_chart(property_map(drone, seen, alerted, track, height=300), width="stretch")

    if res:
        if play:
            for i in range(idx, len(res)):
                render(i)
                time.sleep(speed)
        else:
            render(idx)

# ---------------------------------------------------------------------------------------------- alerts
with tabs[2]:
    f1, f2 = st.columns(2)
    sev = f1.multiselect("Severity", SEVERITIES[::-1], default=["critical", "high", "medium", "low"])
    zone = f2.multiselect("Zone", list(ZONES))
    rows = [a for a in alerts_all if a["severity"] in sev and (not zone or a["zone"] in zone)]
    st.caption(f"{len(rows)} alert(s)")
    for a in rows:
        st.markdown(alert_card(a), unsafe_allow_html=True)
    with st.expander("Rule catalogue"):
        st.dataframe(pd.DataFrame(RULE_CATALOG, columns=["rule", "severity", "fires when"]), hide_index=True, width="stretch")

# ---------------------------------------------------------------------------------------------- logs
with tabs[3]:
    q = st.text_input("Filter logs", placeholder="truck, hoodie, loading dock …")
    logs = ix.query_logs()
    if q:
        logs = [r for r in logs if q.lower() in (r["text"] + " " + (r["context"] or "")).lower()]
    d = df(logs)
    if not d.empty:
        d["time"] = d["ts"].str[11:16]
        st.dataframe(d[["time", "text", "context", "frame_id", "entity_id"]].rename(columns={"text": "log", "frame_id": "frame", "entity_id": "entity"}),
                     hide_index=True, width="stretch", height=480)
    else:
        st.info("No log entries match.")

# ---------------------------------------------------------------------------------------------- frame index
def preset(obj="", zone="any", tr=(dtime(0, 0), dtime(23, 59)), text="", act="any"):
    st.session_state.update(q_obj=obj, q_zone=zone, q_tr=tr, q_text=text, q_act=act)


with tabs[4]:
    st.caption("Every frame is stored with its timestamp, drone telemetry, caption and detections. Query by object, zone, time, activity or free text.")
    for k_, v in dict(q_obj="", q_zone="any", q_tr=(dtime(0, 0), dtime(23, 59)), q_text="", q_act="any").items():
        st.session_state.setdefault(k_, v)
    pc = st.columns(4)
    pc[0].button("Show all truck events", on_click=preset, kwargs=dict(obj="truck"), width="stretch")
    pc[1].button("People after midnight", on_click=preset, kwargs=dict(obj="person", tr=(dtime(0, 0), dtime(5, 0))), width="stretch")
    pc[2].button("Everything at main gate", on_click=preset, kwargs=dict(zone="main gate"), width="stretch")
    pc[3].button("Search: crowbar", on_click=preset, kwargs=dict(text="crowbar"), width="stretch")
    a, b, c_, d_, e_ = st.columns([1, 1, 1.6, 1, 1])
    obj = a.text_input("Object", key="q_obj", placeholder="truck, person, f150, dog…")
    zsel = b.selectbox("Zone", ["any"] + list(ZONES), key="q_zone")
    win = c_.slider("Time window", min_value=dtime(0, 0), max_value=dtime(23, 59), step=timedelta(minutes=15), format="HH:mm", key="q_tr")
    act = d_.selectbox("Activity", ["any", "entering", "leaving", "parked", "loitering", "walking", "standing", "climbing", "unloading", "down"], key="q_act")
    txt = e_.text_input("Free text", key="q_text", placeholder="crowbar, hoodie…")
    tr = None if (win[0] == dtime(0, 0) and win[1] >= dtime(23, 59)) else TimeRange(win[0].hour * 60 + win[0].minute, win[1].hour * 60 + win[1].minute)
    t0 = time.perf_counter()
    frames = ix.query_frames(obj=obj or None, zone=None if zsel == "any" else zsel, time_range=tr, text=txt or None,
                             activity=None if act == "any" else act)
    ms = (time.perf_counter() - t0) * 1000
    st.markdown(f"**{len(frames)} frame(s)** of {counts['frames']} · {ms:.1f} ms")
    if frames:
        out = pd.DataFrame([{"time": f["ts"][11:16], "frame": f["frame_id"], "zone": f["zone"], "caption": f["caption"],
                             "objects": ", ".join(d["label"] for d in f["detections"]) or "—", "battery %": f["battery_pct"],
                             "alt m": f["altitude_m"]} for f in frames])
        st.dataframe(out, hide_index=True, width="stretch", height=420)
    with st.expander("SQL executed"):
        sql, params = ix.last_query
        st.code(sql + "\n-- params: " + str(params), language="sql")

# ---------------------------------------------------------------------------------------------- memory
with tabs[5]:
    ents = df(ix.entities())
    if not ents.empty:
        ents = ents[ents.obj_type != "structure"]
        ents["first"], ents["last"] = ents["first_seen"].str[11:16], ents["last_seen"].str[11:16]
        st.dataframe(ents[["entity_id", "label", "obj_type", "sightings", "entries", "first", "last", "zones"]], hide_index=True, width="stretch")
    st.subheader("Context the agent carries across the whole video")
    for line in agent.context_summary():
        st.markdown(f"- {line}")

# ---------------------------------------------------------------------------------------------- ask
SUGGEST = ["What objects were in the video?", "Show all truck events", "Any alerts after midnight?",
           "How many times did the Ford F150 enter?", "What happened at the main gate?", "What was the drone battery?",
           "Who was loitering?", "What should we do?", "Give me a summary"]
with tabs[6]:
    prompt = None
    sc = st.columns(3)
    for i, s in enumerate(SUGGEST):
        if sc[i % 3].button(s, key=f"sg{i}", width="stretch"):
            prompt = s
    prompt = st.chat_input("Ask a follow-up about the video…") or prompt
    if prompt:
        ans = agent.ask(prompt)
        st.session_state.chat += [{"role": "user", "content": prompt},
                                  {"role": "assistant", "content": ans.text, "meta": f"intent: {ans.intent}" + (" · LLM-phrased" if ans.used_llm else "")}]
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.text(m["content"]) if m["role"] == "assistant" else st.markdown(m["content"])
            if m.get("meta"):
                st.caption(m["meta"])

# ---------------------------------------------------------------------------------------------- sandbox
with tabs[7]:
    st.caption("Test dynamic input and emergencies: send a new frame or telemetry sample to the running agent and watch alerts fire. "
               "Examples: “Flames visible inside garage” · “Person climbing perimeter fence” · “Three people in dark clothing at loading dock”.")
    last = agent.results[-1].ts if agent.results else datetime(2026, 12, 12)
    with st.form("inject"):
        kind = st.radio("Type", ["Video frame", "Telemetry"], horizontal=True)
        t_in = st.time_input("Time", value=dtime(2, 10))
        desc = st.text_input("Frame description (one object per clause, separated by ';')")
        c1, c2, c3, c4, c5 = st.columns(5)
        loc = c1.selectbox("Drone location", list(ZONES))
        alt_m = c2.number_input("Altitude (m)", 0, 300, 30)
        batt = c3.number_input("Battery (%)", 0, 100, 80)
        wind = c4.number_input("Wind (m/s)", 0, 40, 4)
        stat = c5.selectbox("Status", ["ok", "returning", "charging", "gps_lost", "link_lost"])
        go = st.form_submit_button("Send to agent")
    if go:
        ts = datetime.combine(last.date(), t_in)
        item = FrameInput(ts=ts, description=desc) if kind == "Video frame" else Telemetry(ts, loc, alt_m, batt, 0, wind, stat)
        if kind == "Video frame" and not desc.strip():
            st.warning("Type a frame description first.")
        else:
            r = agent.ingest(item)
            st.markdown(f"**{r.caption}**" if r.kind == "frame" else f"Telemetry accepted: {loc}, battery {batt}%")
            for line in r.logs:
                st.markdown(f"- {line}")
            if not r.alerts:
                st.info("No alert raised.")
            for a in r.alerts:
                st.markdown(alert_card(alert_dict(a)), unsafe_allow_html=True)
            st.caption("The new data is now in the index, logs and Q&A.")

# ---------------------------------------------------------------------------------------------- design
with tabs[8]:
    root = Path(__file__).parent / "docs"
    for f in ("FEATURE_SPEC.md", "ARCHITECTURE.md"):
        p = root / f
        if p.exists():
            with st.expander(f.replace("_", " ").replace(".md", "").title(), expanded=(f == "FEATURE_SPEC.md")):
                st.markdown(p.read_text(encoding="utf-8"))
