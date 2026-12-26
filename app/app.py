"""CKD Risk Screener — Streamlit Web Application.

Public educational & clinical decision-support prototype styled for primary health centres.
Theme: Deep Forest Green (#14533C) + Soft Sage (#E7F2EC) + Calm Slate-Blue (#2C5E8A).
Privacy: Uses anonymised Case IDs only. Never enter real patient names or personal details.
"""

import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Ensure local `app/` imports work regardless of working directory
APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from app import db, ml_service

FIGURES_DIR = APP_ROOT / "reports" / "figures"

st.set_page_config(
    page_title="CKD Risk Screener",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# CUSTOM GREEN HEALTHCARE THEME CSS (60-30-10 rule)
# =============================================================================
CUSTOM_CSS = """
<style>
/* Global canvas */
.stApp {
    background-color: #F5F8F6;
    color: #1E2B26;
}
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1220px;
}

/* Deep Forest Green Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #14533C 0%, #0E3B2B 100%);
    color: #FFFFFF;
}
section[data-testid="stSidebar"] * {
    color: #ECF5F0 !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label {
    background-color: rgba(255, 255, 255, 0.06);
    border-radius: 10px;
    padding: 0.55rem 0.85rem;
    margin-bottom: 0.35rem;
    border: 1px solid rgba(255, 255, 255, 0.08);
    transition: all 0.15s ease;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background-color: rgba(255, 255, 255, 0.14);
}
section[data-testid="stSidebar"] .stButton > button {
    background-color: rgba(255, 255, 255, 0.12) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255, 255, 255, 0.25) !important;
    border-radius: 8px;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background-color: rgba(255, 255, 255, 0.22) !important;
}

/* Auth Hero Panel */
.hero-panel {
    background: linear-gradient(155deg, #14533C 0%, #0E3B2B 70%, #1C4B5C 100%);
    color: #FFFFFF;
    border-radius: 18px;
    padding: 2.6rem 2.2rem;
    box-shadow: 0 10px 28px rgba(20, 83, 60, 0.18);
    height: 100%;
}
.hero-panel h1 {
    color: #FFFFFF !important;
    font-size: 2.15rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
}
.hero-sub {
    color: #DCECE4;
    font-size: 1.02rem;
    line-height: 1.5;
    margin-bottom: 1.5rem;
}
.hero-item {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 0.75rem;
    font-size: 0.96rem;
    color: #F0F7F4;
}
.hero-badge {
    display: inline-block;
    margin-top: 1.4rem;
    padding: 0.45rem 0.9rem;
    border-radius: 999px;
    background: rgba(254, 246, 228, 0.16);
    border: 1px solid rgba(254, 215, 130, 0.55);
    color: #FDE7B0;
    font-size: 0.82rem;
    font-weight: 600;
}

/* Clean White Cards */
.ui-card {
    background: #FFFFFF;
    border: 1px solid #E2EAE5;
    border-radius: 14px;
    padding: 1.2rem 1.35rem;
    box-shadow: 0 2px 10px rgba(20, 83, 60, 0.05);
    margin-bottom: 1rem;
}
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2EAE5;
    border-radius: 14px;
    padding: 1.05rem 1.2rem;
    box-shadow: 0 2px 10px rgba(20, 83, 60, 0.05);
    border-top: 4px solid #14533C;
}
.kpi-label {
    font-size: 0.82rem;
    font-weight: 600;
    color: #53665E;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}
.kpi-value {
    font-size: 2rem;
    font-weight: 700;
    color: #1E2B26;
    line-height: 1.2;
    margin: 0.2rem 0;
}
.kpi-sub {
    font-size: 0.8rem;
    color: #6B7C75;
}

/* Banners */
.safety-banner {
    background: #FEF6E4;
    border: 1px solid #F0D28A;
    border-left: 5px solid #B7791F;
    border-radius: 10px;
    padding: 0.8rem 1.1rem;
    color: #5F400E;
    font-size: 0.9rem;
    margin-bottom: 1rem;
}
.slate-note {
    background: #EEF4FA;
    border: 1px solid #C8DDF0;
    border-left: 4px solid #2C5E8A;
    border-radius: 10px;
    padding: 0.7rem 1rem;
    color: #1E3D5A;
    font-size: 0.86rem;
    margin-top: 0.6rem;
}
.risk-box {
    border-radius: 14px;
    padding: 1.25rem 1.35rem;
    margin-bottom: 0.9rem;
}
.pill {
    display: inline-block;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
}
.pill-high { background: #FDECEC; color: #C53030; border: 1px solid #F5BABA; }
.pill-med  { background: #FEF6E4; color: #B7791F; border: 1px solid #F0D28A; }
.pill-low  { background: #E6F4EC; color: #1F7A4F; border: 1px solid #B7DFC7; }
.pill-blue { background: #EEF4FA; color: #2C5E8A; border: 1px solid #C8DDF0; }

/* Primary Buttons */
.stButton > button[kind="primary"] {
    background-color: #14533C;
    border-color: #14533C;
    border-radius: 9px;
    font-weight: 600;
}
.stButton > button[kind="primary"]:hover {
    background-color: #0E3B2B;
    border-color: #0E3B2B;
}

/* Form Input Polish */
div[data-testid="stTextInput"] input,
div[data-testid="stSelectbox"] div[data-baseweb="select"] {
    border-radius: 8px;
}

/* User card in sidebar */
.sidebar-user {
    background: rgba(255, 255, 255, 0.1);
    border-radius: 10px;
    padding: 0.7rem 0.85rem;
    margin-top: 1rem;
    margin-bottom: 0.6rem;
    font-size: 0.85rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# =============================================================================
# CACHED RESOURCES & SESSION INIT
# =============================================================================
@st.cache_resource
def get_cached_ml():
    metadata = ml_service.load_metadata()
    simple_pipe, full_pipe = ml_service.load_pipelines()
    return metadata, simple_pipe, full_pipe


@st.cache_data
def get_cached_samples():
    return ml_service.load_sample_cases()


def init_session():
    db.init_db()
    defaults = {
        "user": None,
        "page": "Dashboard",
        "last_result": None,
        "last_inputs": None,
        "last_case_id": "",
        "last_mode": "",
        "last_features": [],
        "saved_flag": False,
        "form_case_id": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def risk_pill_html(band: str) -> str:
    cls = {"High": "pill-high", "Medium": "pill-med", "Low": "pill-low"}.get(band, "pill-blue")
    return f'<span class="pill {cls}">{band} Risk</span>'


def plot_shap_bars(drivers_chart):
    """Draw a clean horizontal bar chart showing top SHAP drivers (UP = crimson, DOWN = green)."""
    if not drivers_chart:
        return None
    df_d = pd.DataFrame(drivers_chart).iloc[::-1]
    colors = ["#C53030" if d == "UP" else "#1F7A4F" for d in df_d["direction"]]
    fig, ax = plt.subplots(figsize=(6.2, max(2.4, 0.45 * len(df_d) + 0.8)))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.barh(df_d["label"], df_d["impact"], color=colors, height=0.58)
    ax.axvline(0, color="#6B7C75", linewidth=0.9)
    ax.set_xlabel("Impact on model prediction  (← Lower risk  |  Higher risk →)", fontsize=8.5, color="#53665E")
    ax.tick_params(axis="both", labelsize=8.5, colors="#1E2B26")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#DCE4E0")
    ax.spines["bottom"].set_color("#DCE4E0")
    fig.tight_layout()
    return fig


def plot_screening_trend(screenings):
    """Draw a stacked bar chart of Low / Medium / High screenings grouped by week or day."""
    df_s = pd.DataFrame(screenings)
    df_s["date"] = pd.to_datetime(df_s["created_at"], errors="coerce").dt.strftime("%b %d")
    ct = pd.crosstab(df_s["date"], df_s["risk_band"]).reindex(
        columns=["Low", "Medium", "High"], fill_value=0
    )
    # Keep chronological order (latest 8 active dates)
    order = (
        df_s.sort_values("created_at")["date"]
        .drop_duplicates()
        .tolist()[-8:]
    )
    ct = ct.reindex(order, fill_value=0)

    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ct.plot(
        kind="bar",
        stacked=False,
        ax=ax,
        color=["#1F7A4F", "#E09F3E", "#C53030"],
        width=0.72,
    )
    ax.set_ylabel("Screenings", fontsize=8.8, color="#53665E")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0, labelsize=8.2, colors="#1E2B26")
    ax.tick_params(axis="y", labelsize=8.2, colors="#53665E")
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.legend(title="", frameon=False, fontsize=8.2, ncol=3, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#DCE4E0")
    ax.spines["bottom"].set_color("#DCE4E0")
    fig.tight_layout()
    return fig


# =============================================================================
# AUTH SCREEN (Login / Create Account / One-Click Demo)
# =============================================================================
def render_auth_screen():
    left, right = st.columns([1.05, 1.0], gap="large")

    with left:
        st.markdown(
            """
            <div class="hero-panel">
                <div style="font-size:2rem;margin-bottom:0.5rem;">🩺</div>
                <h1>CKD Risk Screener</h1>
                <div class="hero-sub">
                    A public clinical decision-support prototype designed for primary health
                    centres — helping flag <b>possible chronic kidney disease</b> for timely
                    follow-up kidney testing.
                </div>
                <div class="hero-item">✅ &nbsp; <span><b>Simple 7-Input Clinic Mode</b> — no blood lab needed</span></div>
                <div class="hero-item">✅ &nbsp; <span><b>Full 24-Input Lab Mode</b> — benchmark comparison</span></div>
                <div class="hero-item">✅ &nbsp; <span><b>Plain-English Explanations</b> — SHAP + clear next steps</span></div>
                <div class="hero-item">✅ &nbsp; <span><b>Anonymised History</b> — saved securely per account</span></div>
                <div class="hero-badge">⚠️ Decision Support Only • Not a Medical Diagnosis</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.markdown('<div style="height: 0.4rem;"></div>', unsafe_allow_html=True)
        tab_login, tab_signup = st.tabs(["🔐 Sign In", "📝 Create Account"])

        with tab_login:
            with st.form("login_form"):
                st.markdown("#### Welcome back")
                email = st.text_input(
                    "Email address",
                    placeholder="e.g. nurse.ada@clinic.org",
                )
                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter your password",
                )
                submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)
                if submitted:
                    ok, msg, user = db.authenticate_user(email, password)
                    if ok:
                        st.session_state.user = user
                        st.session_state.page = "Dashboard"
                        st.rerun()
                    else:
                        st.error(msg)

            st.markdown("---")
            if st.button("🚀 Try Demo Account (No Signup Required)", use_container_width=True):
                demo_user = db.ensure_demo_user()
                st.session_state.user = demo_user
                st.session_state.page = "Dashboard"
                st.rerun()

            st.markdown(
                '<div class="slate-note">'
                "<b>Privacy notice:</b> This is a public educational prototype trained on "
                "400 anonymised hospital records from India (2015). Use <b>anonymous Case IDs</b> "
                "only — do <b>not</b> enter real patient names, phone numbers, or IDs."
                "</div>",
                unsafe_allow_html=True,
            )

        with tab_signup:
            with st.form("signup_form"):
                st.markdown("#### Create a free account")
                full_name = st.text_input(
                    "Display name",
                    placeholder="e.g. Nurse Ada",
                )
                role = st.selectbox(
                    "Role",
                    ["Primary Health Worker", "Nurse", "Doctor / Clinician", "Student / Reviewer"],
                )
                new_email = st.text_input(
                    "Email address",
                    placeholder="e.g. you@clinic.org",
                )
                pw1 = st.text_input(
                    "Password (min. 8 characters)",
                    type="password",
                    placeholder="Choose a strong password",
                )
                pw2 = st.text_input(
                    "Confirm password",
                    type="password",
                    placeholder="Re-enter your password",
                )
                reg = st.form_submit_button("Create Account", type="primary", use_container_width=True)
                if reg:
                    if pw1 != pw2:
                        st.error("Passwords do not match.")
                    else:
                        ok, msg, user = db.create_user(full_name, new_email, pw1, role=role)
                        if ok:
                            st.success(msg)
                            st.session_state.user = user
                            st.session_state.page = "Dashboard"
                            st.rerun()
                        else:
                            st.error(msg)


# =============================================================================
# PAGE 1: DASHBOARD
# =============================================================================
def render_dashboard(user):
    st.markdown(
        """
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;margin-bottom:0.4rem;">
            <div>
                <h2 style="margin:0;color:#14533C;">Screening Dashboard & Summaries</h2>
                <p style="margin:0.15rem 0 0;color:#53665E;font-size:0.92rem;">
                    Track anonymised screenings, risk bands, and follow-up referrals at a glance.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    screenings = db.list_screenings(user["id"])
    total = len(screenings)
    n_high = sum(1 for s in screenings if s["risk_band"] == "High")
    n_med = sum(1 for s in screenings if s["risk_band"] == "Medium")
    n_low = sum(1 for s in screenings if s["risk_band"] == "Low")

    # Top clinical warning banner
    if n_high > 0:
        st.markdown(
            f'<div class="safety-banner">'
            f"<b>⚠️ Clinical Referral Alert:</b> <b>{n_high} High-Risk case(s)</b> are flagged "
            f"for prompt doctor review and formal kidney function tests (serum creatinine / eGFR). "
            f"This tool supports triage only and does not replace medical diagnosis."
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="safety-banner">'
            "<b>ℹ️ Clinical Notice:</b> This screening tool supports triage and education only — "
            "it does <b>not</b> replace a doctor's diagnosis."
            "</div>",
            unsafe_allow_html=True,
        )

    # 4 KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    kpis = [
        (c1, "Total Screenings", str(total), "Saved anonymised cases", "#14533C"),
        (c2, "High Risk (Refer)", str(n_high), "See doctor / lab tests", "#C53030"),
        (c3, "Medium Risk (Monitor)", str(n_med), "Retest in 2–4 weeks", "#B7791F"),
        (c4, "Low Risk (Routine)", str(n_low), "No urgent flag", "#1F7A4F"),
    ]
    for col, label, val, sub, color in kpis:
        with col:
            st.markdown(
                f'<div class="kpi-card" style="border-top-color:{color};">'
                f'<div class="kpi-label">{label}</div>'
                f'<div class="kpi-value" style="color:{color};">{val}</div>'
                f'<div class="kpi-sub">{sub}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    st.markdown('<div style="height:0.9rem;"></div>', unsafe_allow_html=True)

    if not screenings:
        st.info("No saved screenings yet. Go to **New Screening** to run your first risk check!")
        if st.button("➕ Start New Screening", type="primary"):
            st.session_state.page = "New Screening"
            st.rerun()
        return

    # Trend chart + Latest Case Summary
    col_l, col_r = st.columns([1.3, 1.0], gap="medium")
    with col_l:
        st.markdown('<div class="ui-card"><h4 style="margin:0 0 0.4rem;color:#14533C;">Recent Screenings Trend</h4>', unsafe_allow_html=True)
        fig = plot_screening_trend(screenings)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_r:
        latest = screenings[0]
        band = latest["risk_band"]
        b_info = ml_service.classify_risk_band(latest["approx_score"])
        st.markdown(
            f'<div class="ui-card">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<h4 style="margin:0;color:#14533C;">Latest Case — {latest["case_id"]}</h4>'
            f'{risk_pill_html(band)}'
            f"</div>"
            f'<p style="color:#6B7C75;font-size:0.83rem;margin:0.25rem 0 0.7rem;">'
            f'{latest["created_at"][:10]}  •  {latest["mode"]}'
            f"</p>"
            f'<div style="font-size:0.88rem;margin-bottom:0.75rem;">'
            f'<b>Top Drivers:</b> {latest["top_drivers"]}'
            f"</div>"
            f'<div style="background:{b_info["bg"]};border-left:4px solid {b_info["color"]};'
            f'border-radius:8px;padding:0.7rem 0.9rem;font-size:0.88rem;color:#1E2B26;">'
            f'<b style="color:{b_info["color"]};">{b_info["urgency"]}:</b> {latest["action_text"]}'
            f"</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
        b1, b2 = st.columns(2)
        with b1:
            if st.button("➕ New Screening", type="primary", use_container_width=True):
                st.session_state.page = "New Screening"
                st.rerun()
        with b2:
            if st.button("📂 View All History", use_container_width=True):
                st.session_state.page = "History & Cases"
                st.rerun()

    # Recent history table preview
    st.markdown("#### Recent Saved Screenings (Anonymised)")
    preview = pd.DataFrame([
        {
            "Case ID": s["case_id"],
            "Date": s["created_at"][:10],
            "Mode": s["mode"],
            "Risk Band": s["risk_band"],
            "Top Drivers": s["top_drivers"],
            "Recommended Action": s["action_text"],
        }
        for s in screenings[:5]
    ])
    st.dataframe(preview, use_container_width=True, hide_index=True)


# =============================================================================
# PAGE 2: NEW SCREENING
# =============================================================================
def _apply_sample_to_state(sample_data, feature_list):
    st.session_state["form_case_id"] = sample_data["case_id"]
    vals = sample_data["values"]
    for f in feature_list:
        info = ml_service.FEATURE_INFO[f]
        v = vals.get(f, "")
        key = f"inp_{f}"
        if info["type"] == "number":
            st.session_state[key] = "" if v == "" else str(v)
        elif info["type"] == "select":
            st.session_state[key] = "Not measured" if v == "" else str(v)
        else:
            st.session_state[key] = "Unknown" if v == "" else str(v)
    st.session_state.last_result = None
    st.session_state.saved_flag = False


def _clear_form_state(feature_list):
    st.session_state["form_case_id"] = ""
    for f in feature_list:
        info = ml_service.FEATURE_INFO[f]
        key = f"inp_{f}"
        if info["type"] == "number":
            st.session_state[key] = ""
        elif info["type"] == "select":
            st.session_state[key] = "Not measured"
        else:
            st.session_state[key] = "Unknown"
    st.session_state.last_result = None
    st.session_state.saved_flag = False


def render_new_screening(user, metadata, simple_pipe, full_pipe):
    st.markdown(
        '<h2 style="margin:0;color:#14533C;">New CKD Risk Screening</h2>'
        '<p style="margin:0.15rem 0 0.7rem;color:#53665E;font-size:0.92rem;">'
        'Enter available measurements below. Blank fields are allowed, but too few inputs will trigger a warning.'
        "</p>",
        unsafe_allow_html=True,
    )

    # Mode selector
    mode_choice = st.radio(
        "Choose screening mode:",
        ["Simple Mode (7 Clinic Inputs)", "Full Lab Mode (24 Inputs)"],
        horizontal=True,
        help="Simple Mode uses only basic clinic measurements (no blood lab needed). Full Lab Mode adds blood counts, creatinine, urea, electrolytes, and urine microscopy.",
    )
    is_simple = mode_choice.startswith("Simple")
    feature_list = ml_service.SIMPLE_FEATURES if is_simple else ml_service.FULL_FEATURES
    min_req = ml_service.MIN_SIMPLE_INPUTS if is_simple else ml_service.MIN_FULL_INPUTS
    active_pipe = simple_pipe if is_simple else full_pipe

    # Helpful toolbar: Sample Cases + Glucose Unit Converter
    samples = get_cached_samples()
    tb1, tb2, tb3, tb4 = st.columns([1.15, 1.15, 1.15, 1.4])
    with tb1:
        if "high_risk" in samples:
            st.button(
                "Load High-Risk Sample",
                use_container_width=True,
                on_click=_apply_sample_to_state,
                args=(samples["high_risk"], ml_service.FULL_FEATURES),
            )
    with tb2:
        if "low_risk" in samples:
            st.button(
                "Load Low-Risk Sample",
                use_container_width=True,
                on_click=_apply_sample_to_state,
                args=(samples["low_risk"], ml_service.FULL_FEATURES),
            )
    with tb3:
        st.button(
            "Load Incomplete Sample",
            use_container_width=True,
            on_click=_apply_sample_to_state,
            args=(samples["incomplete"], ml_service.FULL_FEATURES),
        )
    with tb4:
        with st.expander("🔄 Glucose converter (mmol/L → mg/dL)"):
            mmol = st.number_input("Blood glucose (mmol/L)", min_value=1.0, max_value=40.0, value=6.1, step=0.1)
            st.caption(f"Equals **{ml_service.mmol_to_mgdl(mmol)} mg/dL** (use this value in the form).")

    # Main 2-column Screening Workspace
    col_form, col_result = st.columns([1.22, 1.0], gap="large")

    with col_form:
        st.markdown('<div class="ui-card"><h4 style="margin:0 0 0.5rem;color:#14533C;">Patient Measurements (Anonymised)</h4>', unsafe_allow_html=True)

        case_id = st.text_input(
            "Anonymous Case ID",
            key="form_case_id",
            placeholder="e.g. CASE-0105  (do NOT use patient's real name)",
        )

        raw_values = {}
        # Organize fields into clean 2-column grid
        if is_simple:
            sections = [("Clinic Measurements & History (7 inputs)", ml_service.SIMPLE_FEATURES)]
        else:
            sections = [
                ("Basic & Urine Dipstick", ["age", "bp", "sg", "al", "su", "bgr"]),
                ("Blood Chemistry & Blood Counts (Lab)", ["bu", "sc", "sod", "pot", "hemo", "pcv", "wbcc", "rbcc"]),
                ("Urine Microscopy (Lab)", ["rbc", "pc", "pcc", "ba"]),
                ("Medical History & Symptoms", ["htn", "dm", "cad", "appet", "pe", "ane"]),
            ]

        for sec_title, sec_feats in sections:
            st.markdown(f"**{sec_title}**")
            f_cols = st.columns(2)
            for idx, feat in enumerate(sec_feats):
                info = ml_service.FEATURE_INFO[feat]
                key = f"inp_{feat}"
                with f_cols[idx % 2]:
                    label_txt = f"{info['label']} ({info['unit']})" if info.get("unit") else info["label"]
                    if info["type"] == "number":
                        if key not in st.session_state:
                            st.session_state[key] = ""
                        raw_values[feat] = st.text_input(
                            label_txt,
                            key=key,
                            placeholder=info["placeholder"],
                            help=f"{info['normal']} • Valid range: {info['min']:g}–{info['max']:g} {info['unit']}",
                        )
                    elif info["type"] == "select":
                        opts = ["Not measured"] + [str(o) for o in info["options"]]
                        if key not in st.session_state or st.session_state[key] not in opts:
                            st.session_state[key] = "Not measured"
                        raw_values[feat] = st.selectbox(
                            label_txt,
                            options=opts,
                            key=key,
                            help=info["normal"],
                        )
                    else:
                        opts = ["Unknown"] + info["options"]
                        if key not in st.session_state or st.session_state[key] not in opts:
                            st.session_state[key] = "Unknown"
                        raw_values[feat] = st.selectbox(
                            label_txt,
                            options=opts,
                            key=key,
                            help=info["normal"],
                        )

        # Live filled-input progress indicator
        filled = sum(
            1 for f in feature_list
            if raw_values.get(f) not in (None, "", "Unknown", "Not measured")
        )
        progress_val = min(1.0, filled / len(feature_list))
        st.progress(progress_val)
        status_color = "#1F7A4F" if filled >= min_req else "#B7791F"
        st.markdown(
            f'<div style="font-size:0.84rem;color:{status_color};font-weight:600;margin-bottom:0.8rem;">'
            f'{filled} of {len(feature_list)} inputs filled  (minimum required: {min_req})'
            f"</div>",
            unsafe_allow_html=True,
        )

        btn_run, btn_clear = st.columns([2.2, 1.0])
        with btn_run:
            run_clicked = st.button("🔍 Run Risk Screening", type="primary", use_container_width=True)
        with btn_clear:
            st.button(
                "Clear Form",
                use_container_width=True,
                on_click=_clear_form_state,
                args=(ml_service.FULL_FEATURES,),
            )

        st.markdown("</div>", unsafe_allow_html=True)

    with col_result:
        if run_clicked:
            cleaned, errors, missing_cols = ml_service.parse_and_validate_inputs(
                raw_values, feature_list, min_required=min_req
            )
            if errors:
                st.session_state.last_result = None
                st.error("⚠️ Please fix the following before screening:")
                for err in errors:
                    st.markdown(f"- {err}")
            else:
                low_max = metadata["thresholds"]["low_max"]
                high_min = metadata["thresholds"]["high_min"]
                res = ml_service.run_screening(
                    active_pipe, cleaned, feature_list, missing_cols,
                    low_max=low_max, high_min=high_min,
                )
                st.session_state.last_result = res
                st.session_state.last_inputs = cleaned
                st.session_state.last_case_id = case_id.strip().upper() or "CASE-UNLABELED"
                st.session_state.last_mode = mode_choice
                st.session_state.last_features = feature_list
                st.session_state.saved_flag = False

        res = st.session_state.last_result
        if res is None:
            st.markdown(
                '<div class="ui-card" style="text-align:center;padding:2.8rem 1.4rem;">'
                '<div style="font-size:2.2rem;margin-bottom:0.5rem;">🩺</div>'
                '<h4 style="color:#14533C;margin:0 0 0.4rem;">Ready for Screening</h4>'
                '<p style="color:#53665E;font-size:0.9rem;margin:0;">'
                'Enter patient measurements on the left and click <b>Run Risk Screening</b>, '
                'or try one of the sample cases above.'
                "</p>"
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            b = res["band_info"]
            st.markdown(
                f'<div class="risk-box" style="background:{b["bg"]};border:1px solid {b["color"]}55;border-left:6px solid {b["color"]};">'
                f'<div style="font-size:0.78rem;font-weight:700;color:{b["color"]};letter-spacing:0.04em;text-transform:uppercase;">'
                f'{st.session_state.last_case_id}  •  {b["urgency"]}'
                f"</div>"
                f'<div style="font-size:1.55rem;font-weight:800;color:{b["color"]};margin:0.15rem 0 0.45rem;">'
                f'{b["title"]}'
                f"</div>"
                f'<div style="font-size:0.93rem;color:#1E2B26;line-height:1.45;">'
                f'<b>Recommended Next Step:</b> {b["action"]}'
                f"</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

            st.caption(
                f"Approximate model score: **{res['approx_score']:.2f}** (context only — trained on 400 hospital patients, "
                f"so this number is NOT an exact personal percentage)."
            )

            # Transparency box for imputed missing inputs
            if res["missing_filled"]:
                st.warning(
                    "**Missing values filled with typical training values:** "
                    + ", ".join(res["missing_filled"])
                    + ". Results are more reliable when fewer fields are blank."
                )

            # Plain-English SHAP Explanation + chart
            st.markdown('<div class="ui-card"><h4 style="margin:0 0 0.35rem;color:#14533C;">Why the model gave this band (Plain English)</h4>', unsafe_allow_html=True)
            st.markdown(f"<p style='font-size:0.9rem;color:#1E2B26;margin-bottom:0.6rem;'>{res['explanation_text']}</p>", unsafe_allow_html=True)
            fig = plot_shap_bars(res["drivers_chart"])
            if fig is not None:
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
            st.markdown(
                "<p style='font-size:0.79rem;color:#6B7C75;font-style:italic;margin:0.2rem 0 0;'>"
                "SHAP shows which inputs pushed <b>this model's</b> prediction up or down — "
                "it does <b>not</b> prove what medically caused kidney disease."
                "</p></div>",
                unsafe_allow_html=True,
            )

            # Save + Download actions
            act1, act2 = st.columns(2)
            with act1:
                if st.button(
                    "✅ Saved to History" if st.session_state.saved_flag else "💾 Save to Case History",
                    type="primary",
                    disabled=st.session_state.saved_flag,
                    use_container_width=True,
                ):
                    clean_to_store = {
                        k: (None if pd.isna(v) else v)
                        for k, v in st.session_state.last_inputs.items()
                    }
                    db.save_screening(
                        user_id=user["id"],
                        case_id=st.session_state.last_case_id,
                        mode=st.session_state.last_mode,
                        risk_band=b["band"],
                        approx_score=res["approx_score"],
                        action_text=b["action"],
                        explanation_text=res["explanation_text"],
                        top_drivers=res["top_drivers"],
                        inputs=clean_to_store,
                        missing_filled=res["missing_filled"],
                    )
                    st.session_state.saved_flag = True
                    st.success("Case saved to your dashboard history!")
                    st.rerun()

            with act2:
                report_txt = ml_service.build_text_report(
                    st.session_state.last_case_id,
                    st.session_state.last_mode,
                    res,
                    st.session_state.last_inputs,
                    st.session_state.last_features,
                )
                st.download_button(
                    "📄 Download Report (.txt)",
                    data=report_txt,
                    file_name=f"{st.session_state.last_case_id}_ckd_summary.txt",
                    mime="text/plain",
                    use_container_width=True,
                )

            st.markdown(
                '<div class="slate-note">'
                "<b>Safety & Source Notice:</b> Decision-support only — does <b>not</b> replace a doctor's diagnosis. "
                "Trained on 400 anonymised patients from one hospital in Tamil Nadu, India (2015); may not match other populations."
                "</div>",
                unsafe_allow_html=True,
            )


# =============================================================================
# PAGE 3: HISTORY & CASES
# =============================================================================
def render_history(user):
    st.markdown(
        '<h2 style="margin:0;color:#14533C;">History & Saved Cases</h2>'
        '<p style="margin:0.15rem 0 0.8rem;color:#53665E;font-size:0.92rem;">'
        'Review, filter, export, or delete your saved anonymised screening records.'
        "</p>",
        unsafe_allow_html=True,
    )

    screenings = db.list_screenings(user["id"])
    if not screenings:
        st.info("You have no saved screenings yet. Run one on **New Screening** first!")
        return

    f1, f2, f3 = st.columns([1.6, 1.0, 1.1])
    with f1:
        query = st.text_input("Search", placeholder="Search by Case ID or driver (e.g. CASE-0104, albumin)")
    with f2:
        band_filter = st.selectbox("Risk Band", ["All", "High", "Medium", "Low"])
    with f3:
        mode_filter = st.selectbox("Mode", ["All", "Simple (7 Clinic Inputs)", "Full Lab (24 Inputs)"])

    filtered = screenings
    if query.strip():
        q = query.strip().lower()
        filtered = [
            s for s in filtered
            if q in s["case_id"].lower() or q in s["top_drivers"].lower() or q in s["explanation_text"].lower()
        ]
    if band_filter != "All":
        filtered = [s for s in filtered if s["risk_band"] == band_filter]
    if mode_filter != "All":
        filtered = [s for s in filtered if s["mode"] == mode_filter]

    # Export CSV button
    export_df = pd.DataFrame([
        {
            "case_id": s["case_id"],
            "date": s["created_at"][:19].replace("T", " "),
            "mode": s["mode"],
            "risk_band": s["risk_band"],
            "approx_score": round(s["approx_score"], 3),
            "top_drivers": s["top_drivers"],
            "recommended_action": s["action_text"],
            "explanation": s["explanation_text"],
        }
        for s in filtered
    ])
    csv_buf = io.StringIO()
    export_df.to_csv(csv_buf, index=False)

    top_l, top_r = st.columns([3, 1])
    with top_l:
        st.caption(f"Showing **{len(filtered)}** of **{len(screenings)}** saved case(s).")
    with top_r:
        st.download_button(
            "⬇️ Export CSV",
            data=csv_buf.getvalue(),
            file_name="ckd_screening_history.csv",
            mime="text/csv",
            use_container_width=True,
        )

    for s in filtered:
        with st.expander(f"{s['case_id']}  •  {s['risk_band']} Risk  •  {s['created_at'][:10]}  •  {s['mode']}"):
            st.markdown(risk_pill_html(s["risk_band"]), unsafe_allow_html=True)
            st.markdown(f"**Recommended Action:** {s['action_text']}")
            st.markdown(f"**Plain-English Drivers:** {s['explanation_text']}")
            st.caption(f"Approximate model score: {s['approx_score']:.2f} (context only)")
            if s["missing_filled"]:
                st.caption("Missing inputs filled with training medians: " + ", ".join(s["missing_filled"]))
            st.markdown("**Recorded Inputs:**")
            st.json(s["inputs"])
            if st.button("🗑️ Delete this case", key=f"del_{s['id']}"):
                db.delete_screening(s["id"], user["id"])
                st.success(f"Deleted {s['case_id']}.")
                st.rerun()


# =============================================================================
# PAGE 4: MODEL INFO, LIMITS & SAFETY
# =============================================================================
def render_model_info(metadata):
    st.markdown(
        '<h2 style="margin:0;color:#14533C;">Model Info, Limitations & Safety</h2>'
        '<p style="margin:0.15rem 0 0.8rem;color:#53665E;font-size:0.92rem;">'
        'Honest performance numbers, dataset origins, and safety boundaries.'
        "</p>",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="safety-banner">'
        "<b>⚠️ Important Safety & Generalisability Notice:</b> This app is strictly a "
        "decision-support and educational tool — it does <b>not</b> replace a qualified clinician's diagnosis. "
        "It was trained on <b>400 anonymised patients from a single hospital in Tamil Nadu, India (2015)</b>. "
        "Results may not generalise directly to patients in other countries, clinics, or ethnic groups."
        "</div>",
        unsafe_allow_html=True,
    )

    sm = metadata["simple_model"]["test_metrics_at_0_5"]
    fm = metadata["full_model"]["test_metrics_at_0_5"]

    st.markdown("#### Hold-Out Test Performance (80 Unseen Patients: 50 CKD, 30 Not-CKD)")
    metrics_df = pd.DataFrame([
        {
            "Model Version": "Simple Model (7 Clinic Inputs)",
            "Algorithm": metadata["simple_model"]["algorithm"],
            "Recall (95% CI)": f"{sm['recall']['point']:.3f} ({sm['recall']['ci_low']:.3f}–{sm['recall']['ci_high']:.3f})",
            "Specificity": f"{sm['specificity']['point']:.3f}",
            "ROC-AUC (95% CI)": f"{sm['roc_auc']['point']:.3f} ({sm['roc_auc']['ci_low']:.3f}–{sm['roc_auc']['ci_high']:.3f})",
            "Brier": f"{sm['brier']['point']:.3f}",
        },
        {
            "Model Version": "Full Model (24 Lab + Clinic Inputs)",
            "Algorithm": metadata["full_model"]["algorithm"],
            "Recall (95% CI)": f"{fm['recall']['point']:.3f} ({fm['recall']['ci_low']:.3f}–{fm['recall']['ci_high']:.3f})",
            "Specificity": f"{fm['specificity']['point']:.3f}",
            "ROC-AUC (95% CI)": f"{fm['roc_auc']['point']:.3f} ({fm['roc_auc']['ci_low']:.3f}–{fm['roc_auc']['ci_high']:.3f})",
            "Brier": f"{fm['brier']['point']:.3f}",
        },
    ])
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            '<div class="ui-card">'
            '<h4 style="margin:0 0 0.4rem;color:#14533C;">Why We Dropped the Word "Early"</h4>'
            "<p style='font-size:0.9rem;'>In this dataset, <b>193 of 238 CKD patients (81.1%)</b> "
            "already have elevated serum creatinine above 1.2 mg/dL, compared to <b>0%</b> of not-CKD patients. "
            "Therefore, this tool flags <i>possible existing CKD</i> rather than claiming subtle early/pre-symptomatic detection.</p>"
            "</div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="ui-card">'
            '<h4 style="margin:0 0 0.4rem;color:#14533C;">Dataset Citation & Privacy</h4>'
            f"<p style='font-size:0.88rem;'><b>Dataset:</b> {metadata['dataset']['name']} — "
            f"{metadata['dataset']['source']} (ID {metadata['dataset']['uci_id']})<br>"
            f"<b>DOI:</b> <code>{metadata['dataset']['doi']}</code><br>"
            f"<b>URL:</b> {metadata['dataset']['url']}<br>"
            "<b>Privacy:</b> Passwords are salted & hashed (PBKDF2-SHA256). Use anonymous Case IDs only — never real patient names.</p>"
            "</div>",
            unsafe_allow_html=True,
        )

    # Show key evaluation chart from Notebook 02 if available
    comp_fig = FIGURES_DIR / "simple_vs_full_comparison.png"
    cal_fig = FIGURES_DIR / "calibration_and_thresholds.png"
    if comp_fig.exists() or cal_fig.exists():
        st.markdown("#### Model Comparison & Calibration Charts")
        fc1, fc2 = st.columns(2)
        if comp_fig.exists():
            with fc1:
                st.image(str(comp_fig), caption="Simple (7) vs Full (24) Model Comparison", use_container_width=True)
        if cal_fig.exists():
            with fc2:
                st.image(str(cal_fig), caption="Calibration Curve & Threshold Trade-Off", use_container_width=True)


# =============================================================================
# MAIN APP ROUTER
# =============================================================================
def main():
    init_session()

    try:
        metadata, simple_pipe, full_pipe = get_cached_ml()
    except Exception as exc:
        st.error(f"Could not load trained models: {exc}")
        st.stop()

    if st.session_state.user is None:
        render_auth_screen()
        return

    user = st.session_state.user

    # Forest Green Sidebar Navigation
    with st.sidebar:
        st.markdown(
            '<div style="padding:0.2rem 0 0.6rem;">'
            '<div style="font-size:1.25rem;font-weight:800;">🩺 CKD Risk Screener</div>'
            '<div style="font-size:0.76rem;opacity:0.82;">Primary Health Centre Prototype</div>'
            "</div>",
            unsafe_allow_html=True,
        )

        pages = ["Dashboard", "New Screening", "History & Cases", "Model Info & Safety"]
        selected = st.radio(
            "Navigation",
            pages,
            index=pages.index(st.session_state.page),
            label_visibility="collapsed",
        )
        if selected != st.session_state.page:
            st.session_state.page = selected
            st.rerun()

        st.markdown(
            f'<div class="sidebar-user">'
            f'<b>👤 {user["full_name"]}</b><br>'
            f'<span style="opacity:0.82;font-size:0.78rem;">{user["role"]}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
        if st.button("Sign Out", use_container_width=True):
            st.session_state.user = None
            st.session_state.last_result = None
            st.rerun()

    # Render active page
    if st.session_state.page == "Dashboard":
        render_dashboard(user)
    elif st.session_state.page == "New Screening":
        render_new_screening(user, metadata, simple_pipe, full_pipe)
    elif st.session_state.page == "History & Cases":
        render_history(user)
    else:
        render_model_info(metadata)


if __name__ == "__main__":
    main()
