# dashboard/app.py
# ─────────────────────────────────────────────
# Intelligent API Load Balancer — Live Dashboard
# Professional dark-mode monitoring interface
# Run: streamlit run dashboard/app.py
# ─────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.getcwd())

import streamlit as st
import httpx
import time
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from collections import deque
from datetime import datetime
import importlib.util
import config

# ══════════════════════════════════════════════
#  PAGE CONFIG — must be first Streamlit call
# ══════════════════════════════════════════════

st.set_page_config(
    page_title   = "API Load Balancer — Live Monitor",
    page_icon    = "⚡",
    layout       = "wide",
    initial_sidebar_state = "expanded",
)

# ══════════════════════════════════════════════
#  CUSTOM CSS — full design system
# ══════════════════════════════════════════════

st.markdown("""
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Root variables ── */
:root {
    --navy-900: #050E1A;
    --navy-800: #0D1B2A;
    --navy-700: #112236;
    --navy-600: #1A3347;
    --navy-500: #234560;
    --teal:     #00D4AA;
    --teal-dim: #00856A;
    --coral:    #FF6B6B;
    --gold:     #FFD166;
    --purple:   #7B5EA7;
    --blue:     #4DA6FF;
    --green:    #06D6A0;
    --text-primary:   #E8F4FD;
    --text-secondary: #8BAABB;
    --text-muted:     #4A6577;
    --glass-bg:       rgba(26, 51, 71, 0.6);
    --glass-border:   rgba(0, 212, 170, 0.15);
}

/* ── Global background ── */
.stApp {
    background: linear-gradient(135deg, #050E1A 0%, #0D1B2A 50%, #0A1628 100%);
    font-family: 'Inter', sans-serif;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1rem 2rem 2rem 2rem; max-width: 100%; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1B2A 0%, #071220 100%);
    border-right: 1px solid rgba(0, 212, 170, 0.2);
}
[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label {
    color: #8BAABB !important;
    font-size: 0.8rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    font-weight: 500;
}

/* ── Metric cards ── */
.metric-card {
    background: linear-gradient(135deg,
        rgba(26,51,71,0.8) 0%,
        rgba(17,34,54,0.9) 100%);
    border: 1px solid rgba(0, 212, 170, 0.2);
    border-radius: 16px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 0.8rem;
    backdrop-filter: blur(10px);
    position: relative;
    overflow: hidden;
    transition: all 0.3s ease;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, #00D4AA, transparent);
}
.metric-card:hover {
    border-color: rgba(0, 212, 170, 0.5);
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(0, 212, 170, 0.15);
}
.metric-label {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #8BAABB;
    margin-bottom: 0.3rem;
}
.metric-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2rem;
    font-weight: 700;
    color: #00D4AA;
    line-height: 1.1;
}
.metric-value.coral  { color: #FF6B6B; }
.metric-value.gold   { color: #FFD166; }
.metric-value.purple { color: #7B5EA7; }
.metric-value.blue   { color: #4DA6FF; }
.metric-sub {
    font-size: 0.72rem;
    color: #4A6577;
    margin-top: 0.2rem;
    font-family: 'JetBrains Mono', monospace;
}

/* ── Section headers ── */
.section-header {
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #00D4AA;
    border-bottom: 1px solid rgba(0, 212, 170, 0.2);
    padding-bottom: 0.5rem;
    margin: 1.2rem 0 0.8rem 0;
}

/* ── Server status cards ── */
.server-card {
    background: linear-gradient(135deg,
        rgba(26,51,71,0.7),
        rgba(10,22,40,0.9));
    border-radius: 14px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.6rem;
    border: 1px solid rgba(255,255,255,0.06);
    position: relative;
}
.server-card.healthy {
    border-left: 3px solid #06D6A0;
}
.server-card.warning {
    border-left: 3px solid #FFD166;
}
.server-card.critical {
    border-left: 3px solid #FF6B6B;
}
.server-name {
    font-weight: 700;
    font-size: 0.9rem;
    color: #E8F4FD;
    letter-spacing: 0.03em;
}
.server-port {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #4A6577;
}
.server-latency {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.3rem;
    font-weight: 600;
    color: #00D4AA;
}
.status-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    display: inline-block;
    margin-right: 6px;
    animation: pulse 2s infinite;
}
.status-dot.online  { background: #06D6A0; box-shadow: 0 0 8px #06D6A0; }
.status-dot.warning { background: #FFD166; box-shadow: 0 0 8px #FFD166; }
.status-dot.offline { background: #FF6B6B; box-shadow: 0 0 8px #FF6B6B; }

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0.4; }
}

/* ── Algorithm badge ── */
.algo-badge {
    display: inline-block;
    padding: 0.2rem 0.7rem;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    margin-right: 0.4rem;
    margin-bottom: 0.3rem;
}
.algo-badge.dqn    { background: rgba(0,212,170,0.15); color: #00D4AA; border: 1px solid rgba(0,212,170,0.3); }
.algo-badge.ppo    { background: rgba(123,94,167,0.15); color: #7B5EA7; border: 1px solid rgba(123,94,167,0.3); }
.algo-badge.rr     { background: rgba(255,107,107,0.15); color: #FF6B6B; border: 1px solid rgba(255,107,107,0.3); }
.algo-badge.lc     { background: rgba(255,209,102,0.15); color: #FFD166; border: 1px solid rgba(255,209,102,0.3); }
.algo-badge.wrr    { background: rgba(77,166,255,0.15); color: #4DA6FF; border: 1px solid rgba(77,166,255,0.3); }

/* ── Progress bars ── */
.progress-bar-bg {
    background: rgba(255,255,255,0.05);
    border-radius: 4px;
    height: 6px;
    margin-top: 0.3rem;
    overflow: hidden;
}
.progress-bar-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.5s ease;
}

/* ── Alert banner ── */
.alert-banner {
    background: linear-gradient(90deg,
        rgba(255,107,107,0.15),
        rgba(255,107,107,0.05));
    border: 1px solid rgba(255,107,107,0.3);
    border-radius: 10px;
    padding: 0.6rem 1rem;
    color: #FF6B6B;
    font-size: 0.8rem;
    font-weight: 500;
    margin-bottom: 0.6rem;
}

/* ── Title ── */
.dashboard-title {
    font-size: 1.6rem;
    font-weight: 700;
    background: linear-gradient(90deg, #00D4AA, #4DA6FF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -0.02em;
}
.dashboard-subtitle {
    font-size: 0.78rem;
    color: #4A6577;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-top: -0.3rem;
}

/* ── Timestamp ── */
.timestamp {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #4A6577;
}

/* ── Plotly charts dark override ── */
.js-plotly-plot .plotly {
    background: transparent !important;
}

/* ── Selectbox, slider ── */
.stSelectbox > div > div {
    background: rgba(26,51,71,0.8) !important;
    border: 1px solid rgba(0,212,170,0.2) !important;
    color: #E8F4FD !important;
    border-radius: 8px !important;
}
.stSlider .stSlider__track {
    background: rgba(0,212,170,0.2) !important;
}

/* ── Divider ── */
hr {
    border: none;
    border-top: 1px solid rgba(0,212,170,0.1);
    margin: 1rem 0;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(13,27,42,0.8);
    border-radius: 10px;
    padding: 4px;
    gap: 4px;
    border: 1px solid rgba(0,212,170,0.1);
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #8BAABB;
    border-radius: 8px;
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    padding: 0.4rem 1rem;
}
.stTabs [aria-selected="true"] {
    background: rgba(0,212,170,0.15) !important;
    color: #00D4AA !important;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════
#  CHART THEME
# ══════════════════════════════════════════════

CHART_LAYOUT = dict(
    paper_bgcolor = "rgba(0,0,0,0)",
    plot_bgcolor  = "rgba(13,27,42,0.4)",
    font          = dict(family="Inter", color="#8BAABB", size=11),
    margin        = dict(l=40, r=20, t=30, b=40),
    xaxis         = dict(
        gridcolor     = "rgba(255,255,255,0.04)",
        zerolinecolor = "rgba(255,255,255,0.08)",
        tickfont      = dict(family="JetBrains Mono", size=10),
    ),
    yaxis         = dict(
        gridcolor     = "rgba(255,255,255,0.04)",
        zerolinecolor = "rgba(255,255,255,0.08)",
        tickfont      = dict(family="JetBrains Mono", size=10),
    ),
    legend = dict(
        bgcolor     = "rgba(13,27,42,0.8)",
        bordercolor = "rgba(0,212,170,0.2)",
        borderwidth = 1,
        font        = dict(size=10, color="#8BAABB"),
    ),
)

COLORS = {
    "DQN"               : "#00D4AA",
    "PPO"               : "#7B5EA7",
    "Round-Robin"       : "#FF6B6B",
    "Least-Connections" : "#FFD166",
    "Weighted-RR"       : "#4DA6FF",
    "S1"                : "#00D4AA",
    "S2"                : "#FFD166",
    "S3"                : "#FF6B6B",
}


# ══════════════════════════════════════════════
#  SESSION STATE — persistent across reruns
# ══════════════════════════════════════════════

def init_state():
    defaults = {
        "history_s1"     : deque(maxlen=60),
        "history_s2"     : deque(maxlen=60),
        "history_s3"     : deque(maxlen=60),
        "req_count"      : 0,
        "error_count"    : 0,
        "total_latency"  : 0.0,
        "start_time"     : time.time(),
        "http_client"    : None,
        "last_refresh"   : 0.0,
        "routing_history": deque(maxlen=200),
        "latency_history": deque(maxlen=200),
        "ts_history"     : deque(maxlen=200),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ══════════════════════════════════════════════
#  HTTP CLIENT
# ══════════════════════════════════════════════

@st.cache_resource
def get_http_client():
    return httpx.Client(
        timeout = 2.0,
        limits  = httpx.Limits(
            max_connections           = 10,
            max_keepalive_connections = 5,
        )
    )


def fetch_metrics(port):
    """Fetch metrics from one server. Returns dict or None."""
    try:
        client = get_http_client()
        r = client.get(f"http://localhost:{port}/metrics", timeout=1.5)
        return r.json()
    except Exception:
        return None


def fetch_all_metrics():
    """Fetch metrics from all 3 servers simultaneously."""
    results = {}
    for port in config.SERVER_PORTS:
        m = fetch_metrics(port)
        results[port] = m
    return results


# ══════════════════════════════════════════════
#  LOAD EVALUATION RESULTS
# ══════════════════════════════════════════════

@st.cache_data(ttl=300)
def load_summary():
    path = "evaluation/summary.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


@st.cache_data(ttl=300)
def load_results_csv():
    path = config.RESULTS_PATH
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()


@st.cache_data(ttl=300)
def load_training_logs():
    logs = {}
    for algo in ["dqn", "ppo"]:
        path = os.path.join(config.MODEL_DIR, f"{algo}_training_log.json")
        if os.path.exists(path):
            with open(path) as f:
                logs[algo.upper()] = json.load(f)
    return logs


# ══════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0 1.5rem 0;'>
        <div style='font-size:2rem;'>⚡</div>
        <div style='font-size:0.9rem; font-weight:700;
                    color:#00D4AA; letter-spacing:0.05em;'>
            LOAD BALANCER
        </div>
        <div style='font-size:0.65rem; color:#4A6577;
                    letter-spacing:0.1em; text-transform:uppercase;'>
            DRL Monitor v1.0
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">Navigation</div>',
                unsafe_allow_html=True)

    page = st.selectbox(
        "View",
        ["Live Monitor", "Evaluation Results",
         "Training Analysis", "Algorithm Comparison"],
        label_visibility="collapsed"
    )

    st.markdown('<div class="section-header">Settings</div>',
                unsafe_allow_html=True)

    refresh_rate = st.slider(
        "Refresh interval (s)", 1, 10, 2,
        label_visibility="visible"
    )

    auto_refresh = st.toggle("Auto refresh", value=True)

    st.markdown('<div class="section-header">Project Info</div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div style='font-size:0.72rem; color:#4A6577; line-height:1.7;'>
        <div style='color:#8BAABB; font-weight:600;
                    margin-bottom:0.4rem;'>MSc Final Year Project</div>
        Intelligent API Load Balancer<br>
        Using Deep Reinforcement<br>
        Learning (DQN & PPO)<br><br>
        <div style='color:#00D4AA;'>Algorithms tested:</div>
        DQN · PPO · Round-Robin<br>
        Least-Connections · WRR
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(
        f'<div class="timestamp">Updated: '
        f'{datetime.now().strftime("%H:%M:%S")}</div>',
        unsafe_allow_html=True
    )


# ══════════════════════════════════════════════
#  HEADER
# ══════════════════════════════════════════════

col_title, col_status = st.columns([3, 1])
with col_title:
    st.markdown(
        '<div class="dashboard-title">⚡ API Load Balancer Monitor</div>'
        '<div class="dashboard-subtitle">'
        'Deep Reinforcement Learning — Real-time Performance Dashboard'
        '</div>',
        unsafe_allow_html=True
    )

with col_status:
    uptime = int(time.time() - st.session_state["start_time"])
    hrs    = uptime // 3600
    mins   = (uptime % 3600) // 60
    secs   = uptime % 60
    st.markdown(
        f'<div style="text-align:right; padding-top:0.5rem;">'
        f'<div class="timestamp">UPTIME</div>'
        f'<div style="font-family:\'JetBrains Mono\',monospace;'
        f'font-size:1.1rem; color:#00D4AA; font-weight:600;">'
        f'{hrs:02d}:{mins:02d}:{secs:02d}</div>'
        f'<div class="timestamp">'
        f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</div>'
        f'</div>',
        unsafe_allow_html=True
    )

st.markdown("---")


# ══════════════════════════════════════════════
#  PAGE: LIVE MONITOR
# ══════════════════════════════════════════════

if page == "Live Monitor":

    # Fetch live data
    all_m = fetch_all_metrics()

    # ── Top KPI row ───────────────────────────
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)

    # Compute aggregates
    live_lats  = []
    online_cnt = 0
    for port, m in all_m.items():
        if m:
            live_lats.append(m.get("avg_latency", 0))
            online_cnt += 1

    avg_lat = np.mean(live_lats) if live_lats else 0

    with kpi1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Avg Latency</div>
            <div class="metric-value">
                {avg_lat:.0f}<span style="font-size:1rem;
                color:#4A6577;">ms</span>
            </div>
            <div class="metric-sub">across all live servers</div>
        </div>""", unsafe_allow_html=True)

    with kpi2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Servers Online</div>
            <div class="metric-value {'coral' if online_cnt < 3 else ''}">
                {online_cnt}<span style="font-size:1rem;
                color:#4A6577;">/3</span>
            </div>
            <div class="metric-sub">
                {'all healthy' if online_cnt == 3 else 'degraded'}
            </div>
        </div>""", unsafe_allow_html=True)

    with kpi3:
        total_reqs = sum(
            (m or {}).get("total_reqs", 0) for m in all_m.values()
        )
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Total Requests</div>
            <div class="metric-value gold">
                {total_reqs:,}
            </div>
            <div class="metric-sub">since servers started</div>
        </div>""", unsafe_allow_html=True)

    with kpi4:
        total_errs = sum(
            (m or {}).get("total_errors", 0) for m in all_m.values()
        )
        err_pct = (total_errs / max(total_reqs, 1)) * 100
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Error Rate</div>
            <div class="metric-value {'coral' if err_pct > 5 else ''}">
                {err_pct:.2f}<span style="font-size:1rem;
                color:#4A6577;">%</span>
            </div>
            <div class="metric-sub">{total_errs} total errors</div>
        </div>""", unsafe_allow_html=True)

    # ── Server cards + latency chart ──────────
    col_servers, col_chart = st.columns([1, 2])

    with col_servers:
        st.markdown(
            '<div class="section-header">Server Status</div>',
            unsafe_allow_html=True
        )

        server_info = [
            (8001, "Server 1", "Fast · Limited capacity"),
            (8002, "Server 2", "Medium · Stable"),
            (8003, "Server 3", "Slow · Reliable"),
        ]

        for port, name, desc in server_info:
            m = all_m.get(port)

            if m is None:
                status_class = "critical"
                dot_class    = "offline"
                latency_str  = "OFFLINE"
                err_str      = "—"
                cpu_pct      = 0
                q_depth      = 0
            else:
                lat = m.get("avg_latency", 0)
                err = m.get("error_rate", 0)
                cpu = m.get("cpu_load", 0) * 100
                q   = m.get("queue_depth", 0)

                if lat > 200 or err > 0.1:
                    status_class = "critical"
                    dot_class    = "offline"
                elif lat > 100 or err > 0.05:
                    status_class = "warning"
                    dot_class    = "warning"
                else:
                    status_class = "healthy"
                    dot_class    = "online"

                latency_str = f"{lat:.1f}ms"
                err_str     = f"{err*100:.1f}%"
                cpu_pct     = min(100, cpu)
                q_depth     = q

            cpu_color = (
                "#FF6B6B" if cpu_pct > 80 else
                "#FFD166" if cpu_pct > 50 else
                "#00D4AA"
            )

            st.markdown(f"""
            <div class="server-card {status_class}">
                <div style="display:flex;
                            justify-content:space-between;
                            align-items:center;">
                    <div>
                        <span class="status-dot {dot_class}"></span>
                        <span class="server-name">{name}</span>
                        <span class="server-port"> · :{port}</span>
                    </div>
                    <div class="server-latency">{latency_str}</div>
                </div>
                <div style="font-size:0.68rem; color:#4A6577;
                            margin-top:0.3rem;">{desc}</div>
                <div style="display:flex; gap:1rem;
                            margin-top:0.5rem; font-size:0.7rem;">
                    <span style="color:#8BAABB;">
                        ERR <span style="color:#E8F4FD;">{err_str}</span>
                    </span>
                    <span style="color:#8BAABB;">
                        CPU <span style="color:{cpu_color};">{cpu_pct:.0f}%</span>
                    </span>
                    <span style="color:#8BAABB;">
                        QUEUE <span style="color:#E8F4FD;">{q_depth}</span>
                    </span>
                </div>
                <div class="progress-bar-bg">
                    <div class="progress-bar-fill"
                         style="width:{cpu_pct}%;
                                background:{cpu_color};"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    with col_chart:
        st.markdown(
            '<div class="section-header">Live Latency</div>',
            unsafe_allow_html=True
        )

        # Update history
        now = time.time()
        for port, hist_key in [
            (8001, "history_s1"),
            (8002, "history_s2"),
            (8003, "history_s3"),
        ]:
            m   = all_m.get(port)
            val = m.get("avg_latency", None) if m else None
            st.session_state[hist_key].append(
                {"time": now, "latency": val}
            )

        # Build chart
        def make_lat_chart():
            fig = go.Figure()
            series = [
                ("history_s1", "Server 1", COLORS["S1"]),
                ("history_s2", "Server 2", COLORS["S2"]),
                ("history_s3", "Server 3", COLORS["S3"]),
            ]
            for hist_key, label, color in series:
                hist = list(st.session_state[hist_key])
                xs   = list(range(len(hist)))
                ys   = [h["latency"] for h in hist]

                # Fill None gaps
                ys_clean = [
                    y if y is not None else np.nan for y in ys
                ]

                fig.add_trace(go.Scatter(
                    x    = xs,
                    y    = ys_clean,
                    name = label,
                    mode = "lines",
                    line = dict(color=color, width=2),
                    fill = "tozeroy",
                    fillcolor = (
                        f"rgba({int(color[1:3],16)},"
                        f"{int(color[3:5],16)},"
                        f"{int(color[5:7],16)},0.05)"
                    ),
                ))

            layout = CHART_LAYOUT.copy()
            layout.update(dict(
                height     = 280,
                showlegend = True,
                yaxis      = dict(
                    **CHART_LAYOUT["yaxis"],
                    title = "Latency (ms)",
                    range = [0, 300]
                ),
                xaxis = dict(
                    **CHART_LAYOUT["xaxis"],
                    title = "Samples"
                ),
            ))
            fig.update_layout(**layout)
            return fig

        st.plotly_chart(
            make_lat_chart(),
            use_container_width=True,
            config={"displayModeBar": False}
        )

    # ── CPU and Memory row ─────────────────────
    st.markdown(
        '<div class="section-header">Resource Usage</div>',
        unsafe_allow_html=True
    )
    rc1, rc2, rc3 = st.columns(3)

    for col, (port, name) in zip(
        [rc1, rc2, rc3],
        [(8001,"Server 1"),(8002,"Server 2"),(8003,"Server 3")]
    ):
        m = all_m.get(port) or {}
        cpu = m.get("cpu_load", 0) * 100
        mem = m.get("memory", 0)  * 100
        q   = m.get("queue_depth", 0)

        cpu_color = (
            "#FF6B6B" if cpu > 80 else
            "#FFD166" if cpu > 50 else "#00D4AA"
        )
        mem_color = (
            "#FF6B6B" if mem > 85 else
            "#FFD166" if mem > 70 else "#4DA6FF"
        )

        with col:
            fig = go.Figure()
            # Gauge chart for CPU
            fig.add_trace(go.Indicator(
                mode   = "gauge+number",
                value  = cpu,
                title  = dict(
                    text      = f"{name} CPU",
                    font      = dict(size=11, color="#8BAABB")
                ),
                number = dict(
                    suffix    = "%",
                    font      = dict(
                        size  = 22,
                        color = cpu_color,
                        family= "JetBrains Mono"
                    )
                ),
                gauge  = dict(
                    axis      = dict(
                        range     = [0, 100],
                        tickcolor = "#4A6577",
                        tickfont  = dict(size=9)
                    ),
                    bar       = dict(color=cpu_color),
                    bgcolor   = "rgba(255,255,255,0.03)",
                    bordercolor="rgba(0,212,170,0.1)",
                    steps=[
                        dict(range=[0,50],  color="rgba(0,212,170,0.05)"),
                        dict(range=[50,80], color="rgba(255,209,102,0.05)"),
                        dict(range=[80,100],color="rgba(255,107,107,0.05)"),
                    ],
                    threshold=dict(
                        line=dict(color="#FF6B6B", width=2),
                        thickness=0.75, value=80
                    )
                )
            ))
            fig.update_layout(
                height      = 160,
                margin      = dict(l=20, r=20, t=40, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                font        = dict(color="#8BAABB"),
            )
            st.plotly_chart(
                fig,
                use_container_width=True,
                config={"displayModeBar": False}
            )


# ══════════════════════════════════════════════
#  PAGE: EVALUATION RESULTS
# ══════════════════════════════════════════════

elif page == "Evaluation Results":

    st.markdown(
        '<div class="section-header">'
        'Algorithm Performance — 10 Trial Average</div>',
        unsafe_allow_html=True
    )

    summary = load_summary()
    df_raw  = load_results_csv()

    if not summary:
        st.warning("No evaluation results found. "
                   "Run: python evaluation/run_eval.py")
    else:
        # ── KPI comparison row ─────────────────
        algo_names = list(summary.keys())
        n_cols     = len(algo_names)
        cols       = st.columns(n_cols)

        algo_colors = {
            "DQN"              : "00D4AA",
            "PPO"              : "7B5EA7",
            "Round-Robin"      : "FF6B6B",
            "Least-Connections": "FFD166",
            "Weighted-RR"      : "4DA6FF",
        }

        for col, name in zip(cols, algo_names):
            m   = summary[name]
            hex_c = algo_colors.get(name, "8BAABB")
            with col:
                st.markdown(f"""
                <div class="metric-card" style="
                    border-top: 3px solid #{hex_c};
                    text-align: center;">
                    <div class="metric-label">{name}</div>
                    <div style="font-family:'JetBrains Mono',monospace;
                                font-size:1.6rem; font-weight:700;
                                color:#{hex_c};">
                        {m['avg_latency_mean']:.0f}ms
                    </div>
                    <div class="metric-sub">avg latency</div>
                    <hr style="margin:0.5rem 0;
                               border-color:rgba(255,255,255,0.05);">
                    <div style="font-size:0.7rem; color:#8BAABB;
                                line-height:1.8;">
                        P50: {m['p50_mean']:.0f}ms<br>
                        P99: {m['p99_mean']:.0f}ms<br>
                        Err: {m['error_rate_mean']*100:.2f}%
                    </div>
                </div>""", unsafe_allow_html=True)

        # ── Bar chart comparison ───────────────
        tab1, tab2, tab3 = st.tabs(
            ["Latency Comparison", "Tail Latency", "Per-Trial Detail"]
        )

        with tab1:
            fig = go.Figure()
            metrics_to_plot = [
                ("avg_latency_mean", "Avg Latency"),
                ("p50_mean",         "P50"),
                ("p95_mean",         "P95"),
                ("p99_mean",         "P99"),
            ]
            x_pos   = list(range(len(algo_names)))
            bar_gap = 0.15
            offsets = np.linspace(
                -bar_gap * 1.5, bar_gap * 1.5, len(metrics_to_plot)
            )

            metric_colors = ["#00D4AA","#4DA6FF","#FFD166","#FF6B6B"]
            for (key, label), offset, color in zip(
                metrics_to_plot, offsets, metric_colors
            ):
                vals = [summary[n][key] for n in algo_names]
                fig.add_trace(go.Bar(
                    x           = algo_names,
                    y           = vals,
                    name        = label,
                    marker_color= color,
                    opacity     = 0.85,
                ))

            layout = CHART_LAYOUT.copy()
            layout.update(dict(
                height   = 400,
                barmode  = "group",
                yaxis    = dict(
                    **CHART_LAYOUT["yaxis"],
                    title = "Latency (ms)"
                ),
                title    = dict(
                    text     = "Latency Distribution by Algorithm",
                    font     = dict(size=13, color="#E8F4FD"),
                    x        = 0.5,
                ),
            ))
            fig.update_layout(**layout)
            st.plotly_chart(
                fig, use_container_width=True,
                config={"displayModeBar": False}
            )

        with tab2:
            # Box plot of P99 latency distributions
            if not df_raw.empty:
                fig = go.Figure()
                for name in algo_names:
                    subset = df_raw[df_raw["algorithm"] == name]
                    color  = f"#{algo_colors.get(name,'8BAABB')}"
                    fig.add_trace(go.Box(
                        y             = subset["p99_latency"],
                        name          = name,
                        marker_color  = color,
                        line_color    = color,
                        boxmean       = True,
                        fillcolor = (
                        f"rgba({int(color[1:3],16)},"
                        f"{int(color[3:5],16)},"
                        f"{int(color[5:7],16)},0.15)"
                        if len(color) == 7 and color.startswith('#')
                        else "rgba(100,100,100,0.15)"
                    ),
                    ))

                layout = CHART_LAYOUT.copy()
                layout.update(dict(
                    height = 400,
                    yaxis  = dict(
                        **CHART_LAYOUT["yaxis"],
                        title = "P99 Latency (ms)"
                    ),
                    title  = dict(
                        text  = "P99 Tail Latency Distribution "
                                "(10 trials each)",
                        font  = dict(size=13, color="#E8F4FD"),
                        x     = 0.5,
                    ),
                ))
                fig.update_layout(**layout)
                st.plotly_chart(
                    fig, use_container_width=True,
                    config={"displayModeBar": False}
                )

        with tab3:
            if not df_raw.empty:
                display_cols = [
                    "algorithm","trial","avg_latency",
                    "p50_latency","p99_latency","error_rate","throughput"
                ]
                available = [
                    c for c in display_cols if c in df_raw.columns
                ]
                st.dataframe(
                    df_raw[available].style
                    .format({
                        "avg_latency" : "{:.1f}",
                        "p50_latency" : "{:.1f}",
                        "p99_latency" : "{:.1f}",
                        "error_rate"  : "{:.4f}",
                        "throughput"  : "{:.1f}",
                    })
                    .background_gradient(
                        subset=["avg_latency"],
                        cmap="RdYlGn_r"
                    ),
                    use_container_width=True,
                    height=400,
                )


# ══════════════════════════════════════════════
#  PAGE: TRAINING ANALYSIS
# ══════════════════════════════════════════════

elif page == "Training Analysis":

    st.markdown(
        '<div class="section-header">Agent Training History</div>',
        unsafe_allow_html=True
    )

    logs = load_training_logs()

    if not logs:
        st.warning(
            "No training logs found. "
            "Run the training scripts first."
        )
    else:
        # Training KPIs
        kc1, kc2, kc3, kc4 = st.columns(4)
        dqn_r = logs.get("DQN", {}).get("rewards", [])
        ppo_r = logs.get("PPO", {}).get("rewards", [])

        with kc1:
            val = logs.get("DQN", {}).get("best_reward", 0)
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">DQN Best Reward</div>
                <div class="metric-value">{val:.4f}</div>
                <div class="metric-sub">higher = better routing</div>
            </div>""", unsafe_allow_html=True)

        with kc2:
            val = logs.get("PPO", {}).get("best_reward", 0)
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">PPO Best Reward</div>
                <div class="metric-value purple">{val:.4f}</div>
                <div class="metric-sub">higher = better routing</div>
            </div>""", unsafe_allow_html=True)

        with kc3:
            val = len(dqn_r)
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">DQN Steps</div>
                <div class="metric-value gold">{val:,}</div>
                <div class="metric-sub">training timesteps</div>
            </div>""", unsafe_allow_html=True)

        with kc4:
            winner = (
                "PPO" if logs.get("PPO", {}).get("best_reward", -99)
                > logs.get("DQN", {}).get("best_reward", -99)
                else "DQN"
            )
            winner_color = (
                "purple" if winner == "PPO" else ""
            )
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Winner</div>
                <div class="metric-value {winner_color}">
                    {winner}
                </div>
                <div class="metric-sub">by best reward</div>
            </div>""", unsafe_allow_html=True)

        # Reward curve chart
        st.markdown(
            '<div class="section-header">'
            'Reward Convergence Curves</div>',
            unsafe_allow_html=True
        )

        fig = go.Figure()
        for algo, color in [("DQN","#00D4AA"), ("PPO","#7B5EA7")]:
            rewards = logs.get(algo, {}).get("rewards", [])
            if not rewards:
                continue
            # Smooth
            window   = max(1, len(rewards) // 20)
            smoothed = []
            for i in range(len(rewards)):
                s = max(0, i - window)
                smoothed.append(np.mean(rewards[s:i+1]))

            xs = list(range(len(rewards)))

            # Raw (faint)
            fig.add_trace(go.Scatter(
                x       = xs,
                y       = rewards,
                name    = f"{algo} raw",
                mode    = "lines",
                line    = dict(color=color, width=0.5),
                opacity = 0.2,
                showlegend=False,
            ))
            # Smoothed
            fig.add_trace(go.Scatter(
                x    = xs,
                y    = smoothed,
                name = f"{algo} (smoothed)",
                mode = "lines",
                line = dict(color=color, width=2.5),
            ))

        layout = CHART_LAYOUT.copy()
        layout.update(dict(
            height = 380,
            yaxis  = dict(
                **CHART_LAYOUT["yaxis"],
                title = "Reward (higher is better)"
            ),
            xaxis  = dict(
                **CHART_LAYOUT["xaxis"],
                title = "Training steps"
            ),
            title  = dict(
                text  = "DQN vs PPO — Reward During Training",
                font  = dict(size=13, color="#E8F4FD"),
                x     = 0.5,
            ),
            annotations=[dict(
                x=0.02, y=0.05,
                xref="paper", yref="paper",
                text="Random agent baseline ≈ -0.062",
                showarrow=False,
                font=dict(size=10, color="#4A6577"),
            )]
        ))
        fig.update_layout(**layout)
        st.plotly_chart(
            fig, use_container_width=True,
            config={"displayModeBar": False}
        )


# ══════════════════════════════════════════════
#  PAGE: ALGORITHM COMPARISON
# ══════════════════════════════════════════════

elif page == "Algorithm Comparison":

    st.markdown(
        '<div class="section-header">'
        'Head-to-Head Comparison</div>',
        unsafe_allow_html=True
    )

    summary = load_summary()

    if not summary:
        st.warning("Run evaluation first: "
                   "python evaluation/run_eval.py")
    else:
        algo_names  = list(summary.keys())
        algo_colors_list = [
            f"#{v}" for v in [
                "00D4AA","7B5EA7","FF6B6B","FFD166","4DA6FF"
            ]
        ]

        # Radar chart
        categories = [
            "Avg Latency", "P99 Latency",
            "Error Rate", "Throughput"
        ]

        fig = go.Figure()
        for name, color in zip(algo_names, algo_colors_list):
            m    = summary[name]
            # Normalise — lower latency/error = better
            # invert so higher = better on radar
            max_lat  = max(summary[n]["avg_latency_mean"]
                           for n in algo_names)
            max_p99  = max(summary[n]["p99_mean"]
                           for n in algo_names)
            max_err  = max(summary[n]["error_rate_mean"]
                           for n in algo_names) or 0.001
            max_thru = max(summary[n]["throughput_mean"]
                           for n in algo_names)

            values = [
                1 - m["avg_latency_mean"] / max_lat,
                1 - m["p99_mean"]         / max_p99,
                1 - m["error_rate_mean"]  / max_err,
                m["throughput_mean"]      / max_thru,
            ]
            values += [values[0]]  # close loop

            fig.add_trace(go.Scatterpolar(
                r     = values,
                theta = categories + [categories[0]],
                fill  = "toself",
                name  = name,
                line  = dict(color=color, width=2),
                fillcolor = (
                    f"rgba({int(color[1:3],16)},"
                    f"{int(color[3:5],16)},"
                    f"{int(color[5:7],16)},0.13)"
                    if len(color) == 7 and color.startswith('#')
                    else "rgba(100,100,100,0.13)"
                ),
            ))

        fig.update_layout(
            polar  = dict(
                bgcolor   = "rgba(13,27,42,0.6)",
                radialaxis= dict(
                    visible   = True,
                    range     = [0, 1],
                    tickfont  = dict(size=8, color="#4A6577"),
                    gridcolor = "rgba(255,255,255,0.05)",
                ),
                angularaxis=dict(
                    tickfont  = dict(size=10, color="#8BAABB"),
                    gridcolor = "rgba(255,255,255,0.05)",
                ),
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            height       = 420,
            showlegend   = True,
            legend       = CHART_LAYOUT["legend"],
            title        = dict(
                text  = "Algorithm Radar — Higher = Better",
                font  = dict(size=13, color="#E8F4FD"),
                x     = 0.5,
            ),
            font=dict(color="#8BAABB"),
        )
        st.plotly_chart(
            fig, use_container_width=True,
            config={"displayModeBar": False}
        )

        # Improvement table
        st.markdown(
            '<div class="section-header">'
            'Improvement Over Round-Robin</div>',
            unsafe_allow_html=True
        )

        rr_lat = summary.get(
            "Round-Robin", {}
        ).get("avg_latency_mean", 1)
        rr_p99 = summary.get(
            "Round-Robin", {}
        ).get("p99_mean", 1)

        imp_cols = st.columns(len(algo_names))
        for col, name in zip(imp_cols, algo_names):
            m        = summary[name]
            hex_c    = {
                "DQN"              : "00D4AA",
                "PPO"              : "7B5EA7",
                "Round-Robin"      : "FF6B6B",
                "Least-Connections": "FFD166",
                "Weighted-RR"      : "4DA6FF",
            }.get(name, "8BAABB")

            lat_imp = ((rr_lat - m["avg_latency_mean"])
                       / rr_lat * 100)
            p99_imp = ((rr_p99 - m["p99_mean"])
                       / rr_p99 * 100)

            sign_lat = "+" if lat_imp > 0 else ""
            sign_p99 = "+" if p99_imp > 0 else ""

            with col:
                st.markdown(f"""
                <div class="metric-card" style="text-align:center;">
                    <div class="metric-label">{name}</div>
                    <div style="font-family:'JetBrains Mono',monospace;
                                font-size:1.3rem; font-weight:700;
                                color:{'#06D6A0' if lat_imp > 0
                                       else '#FF6B6B'};">
                        {sign_lat}{lat_imp:.1f}%
                    </div>
                    <div class="metric-sub">avg latency</div>
                    <div style="font-size:0.72rem; color:#8BAABB;
                                margin-top:0.3rem;">
                        P99: {sign_p99}{p99_imp:.1f}%
                    </div>
                </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════
#  AUTO REFRESH
# ══════════════════════════════════════════════

if auto_refresh and page == "Live Monitor":
    time.sleep(refresh_rate)
    st.rerun()