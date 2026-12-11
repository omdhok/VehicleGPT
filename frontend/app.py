"""VehicleGPT dashboard.  Run:  streamlit run frontend/app.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import plotly.graph_objects as go
import streamlit as st

import config
from backend import core
from simulator.vehicle_simulator import VehicleSimulator

st.set_page_config(page_title="VehicleGPT", page_icon="🚗", layout="wide")
st.markdown("""<style>
.stApp{background:radial-gradient(circle at 20% 0%,#16264a 0%,#0b1220 55%)}
.hero{padding:18px 24px;border-radius:16px;background:linear-gradient(90deg,#0f2a5c,#1d4ed8 60%,#0ea5e9);margin-bottom:14px}
.hero h1{margin:0;font-size:2rem;color:#fff}.hero p{margin:2px 0 0;color:#dbeafe}
.badge{display:inline-block;padding:3px 12px;border-radius:99px;background:#fbbf24;color:#111;font-weight:700;font-size:.75rem;margin-left:8px}
.card{border:1px solid #243457;border-radius:14px;padding:14px 18px;background:rgba(17,26,46,.85)}
.card .l{color:#94a3b8;font-size:.8rem}.card .v{font-size:1.7rem;font-weight:700}
.HEALTHY{color:#22c55e}.WARNING{color:#f59e0b}.CRITICAL{color:#ef4444}
</style>""", unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>🚗 VehicleGPT <span class="badge">SIMULATED DATA</span></h1>'
            '<p>AI-powered vehicle intelligence assistant · TATA ELXSI TELIPORT Season 4 prototype</p></div>', unsafe_allow_html=True)

# ---------- session state ----------
ss = st.session_state
if "conn" not in ss:
    ss.conn = core.get_conn(); core.clear(ss.conn)
    ss.fault = "overheating"
    ss.sim = VehicleSimulator(seed=42, fault=ss.fault, fault_start_step=0, fault_ramp_steps=600)
    ss.running = True
    for reading in ss.sim.generate(300):
        core.save(ss.conn, reading)
    question = "Why is my vehicle temperature increasing?"
    ss.chat = [("user", question), ("assistant", core.answer(question, core.load(ss.conn, 600)))]

TH = dict(config.THRESHOLDS)
with st.sidebar:
    st.header("⚙️ Controls")
    ss.running = st.toggle("Run simulation", value=ss.running)
    fault = st.selectbox("Inject fault (for demo)", ["None", "overheating", "battery_weak", "fuel_inefficiency"],
                         index=["None", "overheating", "battery_weak", "fuel_inefficiency"].index(ss.fault))
    if fault != ss.fault:
        ss.fault = fault
        ss.sim = VehicleSimulator(seed=None, fault=None if fault == "None" else fault,
                                  fault_start_step=20, fault_ramp_steps=240)
        core.clear(ss.conn)
        ss.chat = [("assistant", "Ask me about temperature, fuel, battery or city vs highway.")]
    if st.button("🔄 Reset data", width="stretch"):
        core.clear(ss.conn); ss.sim = VehicleSimulator(seed=None, fault=None if ss.fault == "None" else ss.fault,
                                                       fault_start_step=20, fault_ramp_steps=240)
        ss.chat = [("assistant", "Ask me about temperature, fuel, battery or city vs highway.")]
    st.subheader("Alert thresholds")
    TH["engine_temp_warn_c"] = st.slider("Temp warning (°C)", 80, 100, 85)
    TH["engine_temp_critical_c"] = st.slider("Temp critical (°C)", 95, 120, 100)
    TH["fuel_low_pct"] = st.slider("Fuel low (%)", 5, 30, 15)
    TH["battery_low_v"] = st.slider("Battery low (V)", 11.0, 13.0, 12.2, 0.1)
    st.caption("All values are SIMULATED. No real vehicle is connected.")


def gauge(v, title, unit, lo, hi, color, bands=None):
    fig = go.Figure(go.Indicator(mode="gauge+number", value=v, number={"suffix": f" {unit}", "font": {"size": 30}},
                                 title={"text": title, "font": {"size": 15}},
                                 gauge={"axis": {"range": [lo, hi]}, "bar": {"color": color}, "bgcolor": "#1e293b",
                                        "steps": bands or []}))
    fig.update_layout(height=210, margin=dict(l=20, r=20, t=50, b=10), paper_bgcolor="rgba(0,0,0,0)", font={"color": "#e5e7eb"})
    return fig


def line(df, col, title, color, hline=None):
    fig = go.Figure(go.Scatter(x=df.timestamp, y=df[col], mode="lines", line=dict(color=color, width=2), fill="tozeroy" if col == "speed_kmh" else None))
    if hline:
        fig.add_hline(y=hline, line_dash="dash", line_color="#ef4444")
    fig.update_layout(title=title, height=260, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(17,26,46,.6)", font={"color": "#e5e7eb"}, xaxis=dict(showgrid=False))
    return fig


def card(label, value, cls=""):
    return f'<div class="card"><div class="l">{label}</div><div class="v {cls}">{value}</div></div>'


def assistant_panel(compact=False, key_suffix=""):
    with st.container(border=True):
        st.subheader("🤖 AI Vehicle Assistant")
        st.caption("I answer only about vehicle health, monitored parameters, trends, and history.")
        qs = ["Why is my engine temperature rising?", "What vehicle parameters changed recently?",
              "Show my battery health trend.", "Summarize my vehicle health history."]
        asked = None
        if compact:
            for i, question in enumerate(qs[:2]):
                if st.button(question, key=f"health-question-{key_suffix}-{i}", width="stretch"):
                    asked = question
        else:
            cols = st.columns(2)
            for i, q in enumerate(qs):
                if cols[i % 2].button(q, key=f"question-{key_suffix}-{i}", width="stretch"):
                    asked = q
        with st.form(f"ask-{key_suffix}", clear_on_submit=True):
            typed = st.text_input("Ask about vehicle health, trends, or history")
            if st.form_submit_button("Send") and typed.strip():
                asked = typed.strip()
        if asked:
            ss.chat.append(("user", asked))
            ss.chat.append(("assistant", core.answer(asked, core.load(ss.conn, 600), TH)))
        messages = ss.chat[-6:] if compact else ss.chat
        for role, msg in messages:
            with st.chat_message(role):
                st.markdown(msg)


@st.fragment(run_every=1.0)
def live():
    if ss.running:
        try:
            core.save(ss.conn, ss.sim.step())
        except Exception as e:
            st.error(f"Simulator error: {e}")
    df = core.load(ss.conn, 300)
    if df.empty:
        st.info("Waiting for data..."); return
    r = df.iloc[-1]
    alerts = core.get_alerts(r, TH); status = core.status_of(alerts)
    g = st.columns(4)
    g[0].plotly_chart(gauge(r.speed_kmh, "Speed", "km/h", 0, 160, "#38bdf8"), width="stretch", key="g1")
    g[1].plotly_chart(gauge(r.rpm, "Engine RPM", "rpm", 0, 7000, "#22c55e", [{"range": [6000, 7000], "color": "#7f1d1d"}]), width="stretch", key="g2")
    g[2].plotly_chart(gauge(r.engine_temp_c, "Engine Temp", "°C", 50, 130, "#f59e0b",
                            [{"range": [TH["engine_temp_warn_c"], TH["engine_temp_critical_c"]], "color": "#78350f"},
                             {"range": [TH["engine_temp_critical_c"], 130], "color": "#7f1d1d"}]), width="stretch", key="g3")
    g[3].plotly_chart(gauge(r.fuel_level_pct, "Fuel", "%", 0, 100, "#a78bfa", [{"range": [0, TH["fuel_low_pct"]], "color": "#7f1d1d"}]), width="stretch", key="g4")
    c = st.columns(5)
    c[0].markdown(card("🔋 Battery", f"{r.battery_voltage_v:.2f} V"), unsafe_allow_html=True)
    c[1].markdown(card("🩺 Vehicle status", status, status), unsafe_allow_html=True)
    c[2].markdown(card("⛽ Efficiency", f"{r.fuel_efficiency_kmpl:.1f} km/l"), unsafe_allow_html=True)
    c[3].markdown(card("📍 Distance", f"{r.distance_km:.2f} km"), unsafe_allow_html=True)
    c[4].markdown(card("🚦 Mode / Gear", f"{r.driving_mode} · {r.gear}"), unsafe_allow_html=True)
    st.write("")
    for sev, msg in alerts:
        (st.error if sev == "critical" else st.warning)(("🚨 " if sev == "critical" else "⚠️ ") + msg)
    if not alerts:
        st.success("✅ All systems normal")
    ch = st.columns(3)
    ch[0].plotly_chart(line(df, "speed_kmh", "Speed trend (km/h)", "#38bdf8"), width="stretch", key="c1")
    ch[1].plotly_chart(line(df, "engine_temp_c", "Temperature trend (°C)", "#f59e0b", TH["engine_temp_critical_c"]), width="stretch", key="c2")
    ch[2].plotly_chart(line(df, "battery_voltage_v", "Battery voltage (V)", "#22c55e", TH["battery_low_v"]), width="stretch", key="c3")


@st.fragment(run_every=3.0)
def analytics_panel():
    df = core.load(ss.conn, 600); A = core.analyze(df, TH)
    if not A["ready"]:
        st.info("Collecting data (need ~30 readings)..."); return
    m = st.columns(4)
    m[0].metric("Temp trend", A["temp_trend"].title(), f"{A['temp_slope']:+.2f} °C/min", delta_color="inverse")
    m[1].metric("Efficiency change", "n/a" if A["eff_change_pct"] is None else f"{A['eff_change_pct']:+.1f} %")
    m[2].metric("Battery", A["batt_status"], f"avg {A['batt_mean']:.2f} V", delta_color="off")
    m[3].metric("Avg / max speed", f"{A['speed_mean']:.0f} / {A['speed_max']:.0f} km/h")
    mov = df[df.speed_kmh > 5].groupby("driving_mode").fuel_efficiency_kmpl.mean().reset_index()
    if not mov.empty:
        fig = go.Figure(go.Bar(x=mov.driving_mode, y=mov.fuel_efficiency_kmpl, marker_color="#38bdf8"))
        fig.update_layout(title="Avg fuel efficiency by driving mode (km/l)", height=300, paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(17,26,46,.6)", font={"color": "#e5e7eb"})
        st.plotly_chart(fig, width="stretch", key="bar1")
    st.dataframe(df.tail(15).iloc[::-1].drop(columns=["id"], errors="ignore"), width="stretch", hide_index=True)


tab1, tab2, tab3 = st.tabs(["📊 Dashboard", "🤖 AI Assistant", "📈 Analytics & History"])
with tab1:
    dashboard_col, assistant_col = st.columns([2.1, 1], gap="large")
    with dashboard_col:
        live()
    with assistant_col:
        assistant_panel(compact=True, key_suffix="dashboard")
with tab2:
    assistant_panel(key_suffix="full")
with tab3:
    analytics_panel()
