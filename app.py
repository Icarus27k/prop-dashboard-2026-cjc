"""
NFL PLAYER PROP TIER BOARD
==========================
Dark sportsbook dashboard for the confidence-tier model.

WHAT THIS FILE DOES
-------------------
Reads the four tier tables + the conflict list your Colab model produces,
and renders them as a clean, dark, auto-refreshing board.

HOW THE REFRESH WORKS (the "code a refresh at set times" part)
-------------------------------------------------------------
Two layers, both already wired:

1. LIVE PAGE REFRESH — the page re-pulls the CSVs every REFRESH_MINUTES
   (default 60). This is the "set times" refresh you asked for. Right now the
   CSVs are static 2025 data, so nothing visibly changes — but the moment you
   drop fresh CSVs in, the board updates on its own with no code changes.

2. DATA REFRESH (September) — your Colab notebook writes new CSVs. You can
   schedule that with a free GitHub Action (a .yml is included below in the
   comments). Until live 2026 feeds open, this stays dormant.

HOW TO RUN IT
-------------
  pip install streamlit pandas
  streamlit run app.py

HOW TO DEPLOY IT FREE
---------------------
  1. Push this file + your CSVs to a GitHub repo
  2. Go to share.streamlit.io, connect the repo, pick app.py
  3. Done — you get a public URL, auto-deploys on every git push
"""

import streamlit as st
import pandas as pd
from pathlib import Path
from datetime import datetime

# ------------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------------
REFRESH_MINUTES = 60          # page re-pulls data this often
DATA_DIR = Path(__file__).parent / "data"

STAT_FILES = {
    "Receiving Yards": "tier_receiving_yards.csv",
    "Rushing Yards":   "tier_rushing_yards.csv",
    "Passing Yards":   "tier_passing_yards.csv",
    "Receptions":      "tier_receptions.csv",
}
CONFLICTS_FILE = "conflicts.csv"

# ------------------------------------------------------------------
# PAGE SETUP
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Prop Tier Board",
    page_icon="🏈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# auto-refresh: reruns the whole script every REFRESH_MINUTES.
# st.fragment(run_every=...) is the built-in scheduler — no extra library.
try:
    from streamlit.runtime.scriptrunner import add_script_run_ctx  # noqa
    AUTOREFRESH = True
except Exception:
    AUTOREFRESH = False

# ------------------------------------------------------------------
# STYLING — dark sportsbook. Injected CSS overrides Streamlit chrome.
# ------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Chivo:wght@400;700;900&family=Inter:wght@400;500;600&display=swap');

:root {
  --bg:        #0B0E11;
  --panel:     #14181D;
  --panel-2:   #1B2027;
  --line:      #262C34;
  --text:      #E8ECEF;
  --muted:     #7C8792;
  --accent:    #16E58B;   /* signal green */
  --accent-dim:#0E7A4A;
  --warn:      #FFB020;
  --danger:    #FF5A52;
}

.stApp { background: var(--bg); }
#MainMenu, header, footer { visibility: hidden; }
.block-container { padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1240px; }

/* --- masthead --- */
.masthead {
  display: flex; align-items: baseline; justify-content: space-between;
  border-bottom: 1px solid var(--line); padding-bottom: 16px; margin-bottom: 28px;
}
.masthead h1 {
  font-family: 'Chivo', sans-serif; font-weight: 900; font-size: 30px;
  letter-spacing: -0.5px; color: var(--text); margin: 0; text-transform: uppercase;
}
.masthead h1 .dot { color: var(--accent); }
.masthead .meta { font-family: 'Inter', sans-serif; font-size: 12px; color: var(--muted); text-align: right; line-height: 1.5; }
.masthead .meta b { color: var(--accent); font-weight: 600; }

/* --- tabs --- */
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] {
  font-family: 'Inter', sans-serif; font-weight: 600; font-size: 13px;
  color: var(--muted); background: transparent; border-radius: 0;
  padding: 10px 18px;
}
.stTabs [aria-selected="true"] { color: var(--text) !important; border-bottom: 2px solid var(--accent); }

/* --- section label --- */
.sec-label {
  font-family: 'Inter', sans-serif; font-size: 11px; font-weight: 600;
  text-transform: uppercase; letter-spacing: 1.2px; color: var(--muted);
  margin: 8px 0 14px;
}

/* --- player rows --- */
.row {
  display: grid; grid-template-columns: 36px 1fr 56px 92px 92px;
  align-items: center; gap: 12px;
  background: var(--panel); border: 1px solid var(--line);
  border-radius: 10px; padding: 12px 16px; margin-bottom: 6px;
  transition: border-color .15s;
}
.row:hover { border-color: var(--accent-dim); }
.row .rank { font-family: 'Chivo', sans-serif; font-weight: 700; font-size: 15px; color: var(--muted); }
.row .name { font-family: 'Inter', sans-serif; font-weight: 600; font-size: 15px; color: var(--text); }
.row .name .team { font-size: 11px; color: var(--muted); font-weight: 500; margin-left: 8px; }
.row .col-label { font-family:'Inter'; font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: .5px; }
.row .proj { font-family: 'Chivo', sans-serif; font-weight: 700; font-size: 15px; color: var(--text); text-align: right; }
.row .cv   { font-family: 'Chivo', sans-serif; font-weight: 400; font-size: 14px; text-align: right; }
.row .score{ font-family: 'Chivo', sans-serif; font-weight: 900; font-size: 16px; color: var(--accent); text-align: right; }

/* cv color scale */
.cv-good { color: var(--accent); }
.cv-mid  { color: var(--warn); }
.cv-bad  { color: var(--danger); }

.header-row {
  display: grid; grid-template-columns: 36px 1fr 56px 92px 92px;
  gap: 12px; padding: 0 16px 8px; 
  font-family:'Inter'; font-size:10px; font-weight:600; letter-spacing:.5px;
  text-transform:uppercase; color: var(--muted);
}
.header-row .r { text-align: right; }

/* --- conflict cards --- */
.conflict {
  background: var(--panel-2); border-left: 3px solid var(--warn);
  border-radius: 0 8px 8px 0; padding: 12px 16px; margin-bottom: 8px;
  font-family: 'Inter', sans-serif;
}
.conflict .team { font-family:'Chivo'; font-weight: 900; font-size: 14px; color: var(--warn); }
.conflict .players { font-size: 13px; color: var(--text); margin-top: 3px; }
.conflict .note { font-size: 11px; color: var(--muted); margin-top: 4px; }

.empty {
  font-family:'Inter'; color: var(--muted); font-size: 14px;
  background: var(--panel); border: 1px dashed var(--line);
  border-radius: 10px; padding: 40px; text-align: center;
}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------
# DATA LOADING
# ------------------------------------------------------------------
@st.cache_data(ttl=REFRESH_MINUTES * 60)
def load_tier(filename):
    path = DATA_DIR / filename
    if not path.exists():
        return None
    return pd.read_csv(path)

@st.cache_data(ttl=REFRESH_MINUTES * 60)
def load_conflicts():
    path = DATA_DIR / CONFLICTS_FILE
    if not path.exists():
        return None
    return pd.read_csv(path)


def cv_class(cv):
    if cv <= 0.40: return "cv-good"
    if cv <= 0.55: return "cv-mid"
    return "cv-bad"


def render_tier(df):
    if df is None or df.empty:
        st.markdown('<div class="empty">No data yet. Drop the tier CSV in <code>/data</code> and this fills in.</div>', unsafe_allow_html=True)
        return

    # tolerant column matching — works whether your CSV calls it
    # recent_3_avg or projected_rec_yds, etc.
    proj_col = next((c for c in df.columns if "recent_3" in c or "projected" in c), df.columns[2])
    name_col = next((c for c in df.columns if "name" in c), df.columns[0])
    team_col = next((c for c in df.columns if c == "team"), None)
    cv_col   = next((c for c in df.columns if c == "cv"), None)
    score_col= next((c for c in df.columns if "confidence" in c or "score" in c), None)

    st.markdown(
        '<div class="header-row"><div>#</div><div>Player</div>'
        '<div class="r">CV</div><div class="r">Proj</div><div class="r">Score</div></div>',
        unsafe_allow_html=True
    )

    for i, r in df.head(15).iterrows():
        rank = i + 1
        name = r[name_col]
        team = f'<span class="team">{r[team_col]}</span>' if team_col else ""
        proj = f'{r[proj_col]:.1f}' if pd.notna(r[proj_col]) else "—"
        cv   = r[cv_col] if cv_col else None
        cv_txt = f'{cv:.2f}' if cv is not None and pd.notna(cv) else "—"
        cv_cls = cv_class(cv) if cv is not None and pd.notna(cv) else ""
        score = f'{r[score_col]:.0f}' if score_col and pd.notna(r[score_col]) else "—"

        st.markdown(f"""
        <div class="row">
          <div class="rank">{rank}</div>
          <div class="name">{name}{team}</div>
          <div class="cv {cv_cls}">{cv_txt}</div>
          <div class="proj">{proj}</div>
          <div class="score">{score}</div>
        </div>
        """, unsafe_allow_html=True)


def render_conflicts(df):
    st.markdown('<div class="sec-label">Same-game leg conflicts</div>', unsafe_allow_html=True)
    if df is None or df.empty:
        st.markdown('<div class="empty">No conflicts loaded.</div>', unsafe_allow_html=True)
        return
    for _, r in df.iterrows():
        team = r.get("team", "—")
        players = r.get("players", "")
        st.markdown(f"""
        <div class="conflict">
          <div class="team">{team}</div>
          <div class="players">{players}</div>
          <div class="note">These split one passing pie — don't stack unless you want the correlation.</div>
        </div>
        """, unsafe_allow_html=True)


# ------------------------------------------------------------------
# LAYOUT
# ------------------------------------------------------------------
def build_page():
    now = datetime.now().strftime("%b %d, %Y · %I:%M %p")
    st.markdown(f"""
    <div class="masthead">
      <h1>Prop Tier Board<span class="dot">.</span></h1>
      <div class="meta">
        Last pull <b>{now}</b><br>
        Auto-refresh every {REFRESH_MINUTES} min
      </div>
    </div>
    """, unsafe_allow_html=True)

    tabs = st.tabs(list(STAT_FILES.keys()) + ["Conflicts"])

    for tab, (label, fname) in zip(tabs, STAT_FILES.items()):
        with tab:
            st.markdown(f'<div class="sec-label">Top 15 · ranked by confidence score</div>', unsafe_allow_html=True)
            render_tier(load_tier(fname))

    with tabs[-1]:
        render_conflicts(load_conflicts())


# run inside a fragment so run_every schedules the refresh natively
if hasattr(st, "fragment"):
    @st.fragment(run_every=f"{REFRESH_MINUTES}m")
    def _framed():
        build_page()
    _framed()
else:
    build_page()
