import html
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from src.prediction import VALID_CATEGORIES, predict_car_price
from src.vehicle_compatibility import (
    add_vehicle_identity_columns,
    get_available_brands,
    get_available_models,
    get_available_years,
    get_available_fuels,
    get_available_transmissions,
    get_compatible_rows,
    get_fixed_specs,
)


# ============================================================
# AUTOVAL | CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed" / "used_cars_cleaned.csv"

st.set_page_config(
    page_title="AUTOVAL | AI Car Price Prediction",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded",
)

HERO_CAR_IMAGE = (
    "https://images.unsplash.com/photo-1555215695-3004980ad54e"
    "?auto=format&fit=crop&w=1500&q=90"
)


# ============================================================
# DATA
# ============================================================

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Processed dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)

    required_columns = {
        "name", "year", "selling_price", "km_driven", "fuel",
        "seller_type", "transmission", "owner", "mileage",
        "engine", "max_power", "torque", "seats",
    }
    missing = required_columns.difference(data.columns)
    if missing:
        raise ValueError(
            "The processed dataset is missing required columns: "
            + ", ".join(sorted(missing))
        )

    data = add_vehicle_identity_columns(data)
    return data


try:
    df = load_data()
except Exception as exc:
    st.error(f"Unable to load the processed vehicle dataset: {exc}")
    st.stop()


def money_inr(value):
    return f"₹{float(value):,.0f}"


def lakh_inr(value):
    return f"₹{float(value) / 100000:.2f} Lakh"


def default_category(feature, preferred):
    choices = sorted(VALID_CATEGORIES[feature])
    return choices.index(preferred) if preferred in choices else 0


def numeric_default(feature):
    value = pd.to_numeric(df[feature], errors="coerce").median()
    return float(value) if pd.notna(value) else 0.0


def numeric_max(feature):
    value = pd.to_numeric(df[feature], errors="coerce").max()
    if pd.isna(value) or value <= 0:
        return 1.0
    return max(float(value) * 1.5, 1.0)


def safe_int(value, fallback=0):
    try:
        if pd.isna(value):
            return fallback
        return int(round(float(value)))
    except (TypeError, ValueError):
        return fallback


# ============================================================
# PURPLE NEON DESIGN SYSTEM
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:ital,wght@0,500;0,600;0,700;1,500;1,600&display=swap');

    :root {
        --bg: #100f10;
        --bg-deep: #090909;
        --sidebar: #0b0a0a;
        --panel: rgba(34, 30, 28, .88);
        --panel-soft: rgba(48, 41, 36, .72);
        --panel-input: rgba(22, 20, 19, .92);
        --line: rgba(220, 190, 150, .22);
        --line-soft: rgba(255, 239, 218, .10);
        --white: #f6f0e8;
        --muted: #b8ada1;
        --muted-2: #85796f;
        --gold: #d8b47b;
        --gold-light: #f2d6a5;
        --gold-deep: #a77b45;
        --green: #78b58a;
        --green-deep: #315b40;
        --radius: 18px;
        --shadow: 0 22px 60px rgba(0, 0, 0, .38);
    }

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp {
        color: var(--white);
        background:
            radial-gradient(ellipse 42% 35% at 88% 5%, rgba(155, 111, 65, .14), transparent 72%),
            radial-gradient(ellipse 40% 35% at 0% 100%, rgba(91, 68, 48, .16), transparent 72%),
            linear-gradient(135deg, #151312 0%, #0c0b0b 58%, #17120f 100%);
    }
    [data-testid="stHeader"] { background: rgba(14, 13, 12, .88); backdrop-filter: blur(18px); }
    [data-testid="stToolbar"] { right: 1rem; }
    [data-testid="stMainBlockContainer"], .block-container {
        width: 100% !important; max-width: 100% !important;
        padding: 1.35rem clamp(1rem, 3vw, 3rem) 3rem !important;
    }
    #MainMenu, footer { visibility: hidden; }
    h1, h2, h3, h4 { color: var(--white); }
    p { color: var(--muted); }

    /* SIDEBAR */
    [data-testid="stSidebar"] {
        min-width: 245px; max-width: 245px;
        background: linear-gradient(180deg, #0b0a09 0%, #12100e 100%);
        border-right: 1px solid var(--line-soft);
    }
    [data-testid="stSidebar"] > div:first-child { background: transparent; }
    [data-testid="stSidebar"] .block-container { padding: 1.35rem 1rem 1.5rem; }
    .brand-lockup { display:flex; align-items:center; gap:13px; padding:8px 8px 34px; }
    .brand-car-icon {
        width:43px; height:43px; display:grid; place-items:center;
        border:1px solid rgba(216,180,123,.42); border-radius:50%;
        color:var(--gold-light); font-family:'Playfair Display',serif;
        font-size:22px; background:rgba(216,180,123,.08);
        box-shadow:0 0 24px rgba(216,180,123,.10);
    }
    .brand-name {
        color:#f7efe5; font-family:'Playfair Display',serif;
        font-size:21px; font-weight:600; letter-spacing:-.5px; white-space:nowrap;
    }
    .brand-name span { color:var(--gold); font-family:'DM Sans',sans-serif; font-size:10px; letter-spacing:2px; }
    .side-caption { margin:7px 9px 11px; color:#8b7e70; font-size:9px; font-weight:700; letter-spacing:2px; text-transform:uppercase; }
    [data-testid="stSidebar"] [data-testid="stRadio"] > label { display:none; }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] { gap:7px; }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label {
        min-height:46px; padding:9px 12px; border:1px solid transparent;
        border-radius:11px; background:transparent; transition:all .18s ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:hover {
        background:rgba(255,255,255,.045); border-color:var(--line-soft);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
        background:linear-gradient(110deg, rgba(216,180,123,.22), rgba(167,123,69,.12));
        border-color:rgba(216,180,123,.42);
        box-shadow:inset 3px 0 0 var(--gold), 0 8px 22px rgba(0,0,0,.16);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label p {
        color:#c5b9ac !important; font-size:12px; font-weight:600;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) p {
        color:#f5dfbd !important; font-weight:700;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] input { display:none; }
    .sidebar-bottom {
        margin:42px 7px 0; padding:14px 12px; border:1px solid var(--line);
        border-radius:12px; background:rgba(255,255,255,.025);
        color:#9b8f82; font-size:9px; line-height:1.8;
    }
    .sidebar-bottom strong { color:#e5d4bd; font-size:10px; letter-spacing:1px; }

    /* TOP BAR AND HERO */
    .topline {
        display:flex; align-items:center; justify-content:space-between; gap:16px;
        margin:0 0 16px; color:#b9aa98; font-size:10px; font-weight:700;
        letter-spacing:2px; text-transform:uppercase;
    }
    .topline-right { display:flex; align-items:center; gap:15px; color:#b9aa98; font-size:17px; }
    .profile-dot {
        width:31px; height:31px; display:grid; place-items:center; border-radius:50%;
        color:#211a13; background:linear-gradient(135deg,#f0d6aa,#a77b45);
        font-size:12px; font-weight:800;
    }
    .hero {
        position:relative; isolation:isolate; overflow:hidden; min-height:300px;
        display:flex; align-items:center; padding:28px 34px 34px; margin-bottom:8px;
        border:1px solid rgba(224,194,153,.19); border-radius:19px;
        background:
            linear-gradient(90deg,rgba(13,12,11,.97) 0%,rgba(13,12,11,.87) 32%,rgba(13,12,11,.30) 65%,rgba(13,12,11,.08) 100%),
            linear-gradient(0deg,rgba(13,12,11,.22),rgba(13,12,11,.02)),
            url("https://images.unsplash.com/photo-1503376780353-7e6692767b70?auto=format&fit=crop&w=1800&q=90") center 54% / cover no-repeat;
        box-shadow:var(--shadow);
    }
    .hero:before {
        content:""; position:absolute; z-index:-1; inset:0;
        background:radial-gradient(ellipse at 76% 72%,rgba(216,180,123,.15),transparent 38%);
        pointer-events:none;
    }
    .hero-copy { position:relative; z-index:2; max-width:590px; }
    .hero-kicker {
        margin-bottom:17px; color:var(--gold); font-size:10px; font-weight:700;
        letter-spacing:3px; text-transform:uppercase;
    }
    .hero-heading {
        margin:0; color:#f7f0e7; font-family:'Playfair Display',serif;
        font-size:clamp(39px,4.5vw,62px); font-weight:500; line-height:1.02;
        letter-spacing:-1.5px;
    }
    .hero-heading .accent { color:var(--gold-light); font-style:italic; text-shadow:0 3px 25px rgba(216,180,123,.18); }
    .hero-cursor { display:none; }
    .hero-subtitle { margin-top:16px; color:#c6b9aa; font-size:13px; line-height:1.65; max-width:390px; }
    .hero-tag {
        display:inline-flex; align-items:center; gap:7px; margin-top:19px; padding:8px 12px;
        border:1px solid rgba(216,180,123,.32); border-radius:999px;
        background:rgba(26,22,18,.54); color:#e7c99a; font-size:9px;
        font-weight:700; letter-spacing:1.3px;
    }

    /* PANELS AND FORMS */
    .main-grid-heading {
        margin:12px 0 13px; color:#9b8b78; font-size:9px; font-weight:700;
        letter-spacing:2px; text-transform:uppercase;
    }
    div[data-testid="stForm"] {
        padding:21px 21px 18px; border:1px solid var(--line);
        border-radius:var(--radius);
        background:linear-gradient(145deg,rgba(46,39,34,.94),rgba(23,21,19,.97));
        box-shadow:var(--shadow),inset 0 1px 0 rgba(255,255,255,.035);
    }
    .form-heading-row { display:flex; align-items:center; gap:13px; margin-bottom:8px; }
    .form-icon {
        width:45px; height:45px; display:grid; place-items:center;
        border:1px solid rgba(216,180,123,.35); border-radius:50%;
        background:rgba(216,180,123,.10); color:var(--gold-light);
        font-size:22px; box-shadow:0 0 22px rgba(216,180,123,.09);
    }
    .form-title {
        color:#f6eee4; font-family:'Playfair Display',serif;
        font-size:20px; font-weight:600; letter-spacing:-.2px;
    }
    .form-subtitle { margin-top:4px; color:#b6a99b; font-size:10px; line-height:1.5; }
    .field-label { margin:13px 0 7px; color:#e4d8ca; font-size:10px; font-weight:600; }
    div[data-testid="stForm"] label { color:#e2d7ca !important; font-size:10px !important; font-weight:600 !important; }
    div[data-testid="stSelectbox"] [data-baseweb="select"] > div,
    div[data-testid="stNumberInput"] [data-baseweb="input"] > div,
    div[data-testid="stTextInput"] [data-baseweb="input"] > div {
        min-height:42px; border:1px solid rgba(220,190,150,.25) !important;
        border-radius:9px !important; background:rgba(18,17,16,.88) !important;
        color:#f5eee5 !important; transition:border-color .16s ease,box-shadow .16s ease;
    }
    div[data-testid="stSelectbox"] [role="combobox"],
    div[data-testid="stSelectbox"] [role="combobox"] *,
    div[data-testid="stNumberInput"] input, div[data-testid="stTextInput"] input {
        color:#f5eee5 !important; -webkit-text-fill-color:#f5eee5 !important; font-size:11px !important;
    }
    div[data-testid="stSelectbox"] [data-baseweb="select"]:focus-within,
    div[data-testid="stNumberInput"] [data-baseweb="input"]:focus-within,
    div[data-testid="stTextInput"] [data-baseweb="input"]:focus-within {
        border-color:var(--gold) !important;
        box-shadow:0 0 0 2px rgba(216,180,123,.14),0 0 17px rgba(216,180,123,.08) !important;
    }
    div[data-testid="stNumberInput"] button { background:#28221c !important; color:var(--gold-light) !important; border-color:var(--line) !important; }
    /* Primary action: deep emerald keeps the champagne palette without sacrificing contrast. */
    div[data-testid="stButton"] button[kind="primary"],
    div[data-testid="stFormSubmitButton"] button {
        min-height:49px;
        margin-top:13px;
        border:1px solid rgba(216,180,123,.58) !important;
        border-radius:999px !important;
        background:linear-gradient(105deg,#28583c 0%,#1f4932 55%,#173a29 100%) !important;
        color:#fff8ed !important;
        -webkit-text-fill-color:#fff8ed !important;
        font-size:13px !important;
        font-weight:800 !important;
        letter-spacing:.25px;
        opacity:1 !important;
        box-shadow:0 8px 25px rgba(24,75,47,.30), inset 0 1px 0 rgba(255,255,255,.08);
        transition:transform .18s ease,box-shadow .18s ease,filter .18s ease;
    }
    div[data-testid="stButton"] button[kind="primary"]:hover:not(:disabled),
    div[data-testid="stFormSubmitButton"] button:hover:not(:disabled) {
        background:linear-gradient(105deg,#34734d 0%,#28583c 55%,#1e4932 100%) !important;
        color:#ffffff !important;
        -webkit-text-fill-color:#ffffff !important;
        transform:translateY(-2px);
        box-shadow:0 12px 30px rgba(24,75,47,.40),0 0 18px rgba(120,181,138,.12);
    }
    div[data-testid="stButton"] button[kind="primary"]:disabled,
    div[data-testid="stFormSubmitButton"] button:disabled {
        background:linear-gradient(105deg,#28583c 0%,#1f4932 55%,#173a29 100%) !important;
        color:#fff8ed !important;
        -webkit-text-fill-color:#fff8ed !important;
        opacity:1 !important;
        cursor:not-allowed;
        filter:saturate(.72);
    }
    div[data-testid="stButton"] button[kind="secondary"] {
        border:1px solid var(--line) !important; border-radius:999px !important;
        background:rgba(255,255,255,.035) !important; color:#e7d6be !important;
    }
    details[data-testid="stExpander"] {
        margin-top:9px; border:1px solid var(--line); border-radius:10px;
        background:rgba(8,7,7,.32);
    }
    details[data-testid="stExpander"] summary { color:#d5c6b4; font-size:10px; }

    /* PRICE PANEL */
    .result-card {
        height:100%; min-height:360px; padding:22px 21px 19px;
        border:1px solid var(--line); border-radius:var(--radius);
        background:
            radial-gradient(ellipse at 92% 0%,rgba(216,180,123,.12),transparent 40%),
            linear-gradient(145deg,rgba(45,38,33,.96),rgba(18,17,16,.98));
        box-shadow:var(--shadow),inset 0 1px 0 rgba(255,255,255,.035);
    }
    .result-heading { display:flex; align-items:center; gap:11px; color:#f7efe5; font-family:'Playfair Display',serif; font-size:19px; font-weight:600; }
    .result-heading-icon {
        width:42px; height:42px; display:grid; place-items:center; border-radius:50%;
        background:rgba(216,180,123,.12); color:var(--gold-light); font-size:21px;
        border:1px solid rgba(216,180,123,.22);
    }
    .result-pill {
        display:inline-block; margin-top:16px; padding:7px 12px;
        border:1px solid rgba(120,181,138,.25); border-radius:999px;
        background:rgba(49,91,64,.17); color:#a9d5b3; font-size:10px; font-weight:700;
    }
    .result-price {
        margin-top:15px; color:#f3d7a8; font-family:'Playfair Display',serif;
        font-size:clamp(31px,3vw,46px); font-weight:600; letter-spacing:-1px;
        line-height:1.15; overflow-wrap:anywhere;
    }
    .result-price .currency { color:var(--gold-light); text-shadow:0 0 20px rgba(216,180,123,.24); }
    .result-caption { margin-top:8px; color:#b6a99b; font-size:11px; }
    .chart-wrap {
        position:relative; isolation:isolate; overflow:hidden; margin:17px -2px 4px;
        height:91px; border-bottom:1px solid rgba(220,190,150,.12);
        border-radius:8px 8px 0 0;
        background:linear-gradient(180deg,rgba(216,180,123,.045),transparent 90%);
    }
    /* Decorative, explicitly illustrative visual only; not a market forecast. */
    .chart-area {
        position:absolute; inset:0;
        background:linear-gradient(180deg,rgba(216,180,123,.28),rgba(167,123,69,.01));
        clip-path:polygon(0 80%,8% 70%,16% 73%,24% 56%,32% 63%,40% 43%,48% 48%,56% 31%,64% 43%,72% 22%,80% 30%,88% 13%,95% 24%,100% 8%,100% 100%,0 100%);
        z-index:1;
    }
    .chart-line {
        position:absolute; inset:0;
        background:linear-gradient(90deg,#a77b45,#f0d4a4 55%,#c69a60);
        clip-path:polygon(0 78%,8% 68%,16% 71%,24% 54%,32% 61%,40% 41%,48% 46%,56% 29%,64% 41%,72% 20%,80% 28%,88% 11%,95% 22%,100% 6%,100% 9%,95% 25%,88% 14%,80% 31%,72% 23%,64% 44%,56% 32%,48% 49%,40% 44%,32% 64%,24% 57%,16% 74%,8% 71%,0 81%);
        filter:drop-shadow(0 0 5px rgba(240,212,164,.55)); z-index:2;
    }
    .chart-dot {
        position:absolute; right:0; top:5%; width:9px; height:9px;
        border:2px solid #fff0d2; border-radius:50%; background:var(--gold);
        box-shadow:0 0 12px 3px rgba(216,180,123,.55); z-index:3;
    }
    .result-stats { display:grid; grid-template-columns:1fr 1fr; gap:9px; margin-top:12px; }
    .result-stat {
        min-width:0; padding:12px 11px; border:1px solid var(--line);
        border-radius:12px; background:rgba(10,9,8,.48);
    }
    .result-stat-label { color:#aa9d8f; font-size:9px; font-weight:600; }
    .result-stat-value { margin-top:5px; color:#f1e7da; font-size:13px; font-weight:700; overflow-wrap:anywhere; }
    .result-stat-icon { float:right; color:var(--gold); font-size:17px; }
    .result-footnote { margin-top:13px; color:#978b7e; font-size:9px; line-height:1.6; }

    /* SUPPORTING CARDS AND SECONDARY PAGES */
    .feature-card {
        display:flex; align-items:center; gap:15px; min-height:88px; padding:17px 18px;
        border:1px solid var(--line); border-radius:15px;
        background:linear-gradient(135deg,rgba(43,37,32,.92),rgba(20,18,16,.95));
        box-shadow:0 12px 28px rgba(0,0,0,.18);
    }
    .feature-icon { flex:0 0 38px; color:var(--gold); font-size:27px; text-align:center; }
    .feature-title { color:#f2e9dd; font-size:12px; font-weight:750; }
    .feature-copy { margin-top:5px; color:#a99b8c; font-size:10px; line-height:1.45; }
    .section-title { margin:7px 0 4px; color:#f5eee5; font-family:'Playfair Display',serif; font-size:29px; font-weight:600; }
    .section-copy { color:#b2a597; font-size:11px; line-height:1.7; }
    .dark-panel {
        padding:19px; border:1px solid var(--line); border-radius:15px;
        background:linear-gradient(145deg,rgba(43,37,32,.92),rgba(20,18,16,.96));
        box-shadow:0 12px 28px rgba(0,0,0,.15);
    }
    .footer {
        margin-top:35px; padding-top:17px; border-top:1px solid var(--line-soft);
        color:#807467; text-align:center; font-size:9px; line-height:1.8;
    }
    div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
    div[data-testid="stSlider"] label,
    div[data-testid="stSelectbox"]:not([data-testid="stForm"] *) label { color:#dfd2c2 !important; }
    .stAlert { border-radius:11px; }
    [data-testid="stMetric"] {
        padding:14px; border:1px solid var(--line); border-radius:13px;
        background:rgba(35,30,26,.7);
    }

    @media (max-width:1000px) {
        .block-container { padding-left:1.2rem; padding-right:1.2rem; }
        .hero { min-height:260px; }
        .hero-heading { font-size:clamp(35px,5vw,52px); }
    }
    @media (max-width:700px) {
        [data-testid="stSidebar"] { min-width:220px; max-width:220px; }
        .block-container { padding:1rem .9rem 2rem; }
        .hero { min-height:245px; padding:18px 15px; background-position:62% center; }
        .hero-heading { font-size:36px; letter-spacing:-.8px; }
        .hero-subtitle { font-size:12px; max-width:290px; }
        .result-card { min-height:0; }
        .result-price { font-size:34px; }
    }
    </style>

    """,
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div class="brand-lockup">
            <div class="brand-car-icon">⌁</div>
            <div class="brand-name">AUTOVAL <span>AI</span></div>
        </div>
        <div class="side-caption">Workspace</div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Main navigation",
        [
            "⌂   Predict Price",
            "▥   Explore Data",
            "⌘   Model Insights",
            "◷   My Predictions",
            "ⓘ   About",
        ],
        index=0,
        label_visibility="collapsed",
        key="autoval_page",
    )

    st.markdown(
        """
        <div class="sidebar-bottom">
            <strong>AUTOVAL INTELLIGENCE</strong><br>
            AI-assisted used-car valuation<br>
            <span style="color:#6F6881;">Indian used-car dataset</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# TOP BAR
# ============================================================

st.markdown(
    """
    <div class="topline">
        <span>AUTOMOTIVE VALUATION</span>
        <div class="topline-right">
            <span title="Notifications">♧</span>
            <span class="profile-dot">A</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# PREDICT PRICE PAGE
# ============================================================

if page.startswith("⌂"):
    st.markdown(
        f"""
        <section class="hero">
            <div class="hero-copy">
                <div class="hero-kicker">Car Price Prediction</div>
                <h1 class="hero-heading">
                    Estimate the<br>
                    <span class="accent">True Market Value</span><br>
                    of Any Car <span class="hero-cursor">|</span>
                </h1>
                <div class="hero-subtitle">
                    A machine-learning model that estimates used-car prices using real market data.
                </div>
                <div class="hero-tag">✦ &nbsp; INTELLIGENT VEHICLE VALUATION</div>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="main-grid-heading">VEHICLE VALUATION WORKSPACE</div>', unsafe_allow_html=True)
    form_col, result_col = st.columns([1.55, .95], gap="large")

    with form_col:
        st.markdown(
            """
            <div class="form-heading-row">
                <div class="form-icon">♧</div>
                <div>
                    <div class="form-title">Enter Car Details</div>
                    <div class="form-subtitle">
                        Enter the car specifications to get an instant price prediction.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # These selectors are deliberately outside a Streamlit form so that
        # dependent options refresh immediately when the user changes a choice.
        brand_options = get_available_brands(df)
        if not brand_options:
            st.error("No supported vehicle brands were found in the dataset.")
            st.stop()

        if st.session_state.get("brand") not in brand_options:
            st.session_state["brand"] = (
                "Maruti" if "Maruti" in brand_options else brand_options[0]
            )

        row_one = st.columns(3, gap="medium")

        with row_one[0]:
            brand = st.selectbox(
                "Make",
                brand_options,
                key="brand",
            )

        model_options = get_available_models(df, brand)
        if not model_options:
            st.warning("No model variants are available for this make.")
            st.stop()
        if st.session_state.get("model_variant") not in model_options:
            st.session_state["model_variant"] = model_options[0]

        with row_one[1]:
            model_variant = st.selectbox(
                "Model / Variant",
                model_options,
                key="model_variant",
                help="Only exact model/variant names present in the training dataset are listed.",
            )

        year_options = get_available_years(df, brand, model_variant)
        if not year_options:
            st.error("No manufacturing years are recorded for this variant.")
            st.stop()
        if st.session_state.get("year") not in year_options:
            st.session_state["year"] = year_options[0]

        with row_one[2]:
            year = st.selectbox(
                "Manufacturing Year",
                year_options,
                key="year",
                disabled=len(year_options) == 1,
                help=(
                    "Automatically fixed because the dataset contains only one year."
                    if len(year_options) == 1
                    else "Choose only a manufacturing year recorded for this exact variant."
                ),
            )

        fuel_options = get_available_fuels(
            df, brand, model_variant, year
        )
        if not fuel_options:
            st.error("No fuel type is recorded for this vehicle selection.")
            st.stop()
        if st.session_state.get("fuel") not in fuel_options:
            st.session_state["fuel"] = fuel_options[0]

        transmission_options = get_available_transmissions(
            df, brand, model_variant, year, st.session_state["fuel"]
        )
        if not transmission_options:
            st.error("No transmission is recorded for this vehicle selection.")
            st.stop()
        if st.session_state.get("transmission") not in transmission_options:
            st.session_state["transmission"] = transmission_options[0]

        row_two = st.columns(3, gap="medium")

        with row_two[0]:
            fuel = st.selectbox(
                "Fuel Type",
                fuel_options,
                key="fuel",
                disabled=len(fuel_options) == 1,
                help="Only fuel types recorded for this variant and year are available.",
            )

        # Recalculate transmission options after the fuel selector is rendered.
        transmission_options = get_available_transmissions(
            df, brand, model_variant, year, fuel
        )
        if st.session_state.get("transmission") not in transmission_options:
            st.session_state["transmission"] = transmission_options[0]

        with row_two[1]:
            transmission = st.selectbox(
                "Transmission",
                transmission_options,
                key="transmission",
                disabled=len(transmission_options) == 1,
                help="Only transmissions recorded for this exact vehicle selection are available.",
            )

        with row_two[2]:
            km_driven = st.number_input(
                "Kilometers Driven",
                min_value=0,
                max_value=1_000_000,
                value=safe_int(numeric_default("km_driven")),
                step=1000,
                key="km_driven",
            )

        compatible_rows = get_compatible_rows(
            df, brand, model_variant, year, fuel, transmission
        )
        fixed_specs, spec_fallbacks = get_fixed_specs(df, compatible_rows)

        # Disabled widgets can retain old session-state values after a vehicle
        # selection changes. Synchronize them before creating the widgets.
        fixed_widget_values = {
            "fixed_seats": int(fixed_specs["seats"]),
            "fixed_engine": float(fixed_specs["engine"]),
            "fixed_max_power": float(fixed_specs["max_power"]),
            "fixed_mileage": float(fixed_specs["mileage"]),
            "fixed_torque": float(fixed_specs["torque"]),
        }
        for widget_key, widget_value in fixed_widget_values.items():
            if st.session_state.get(widget_key) != widget_value:
                st.session_state[widget_key] = widget_value

        st.markdown(
            '<div class="main-grid-heading">DATASET-VERIFIED VEHICLE SPECIFICATIONS</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "These specifications are populated from matching dataset records and cannot be manually altered."
        )

        extra_one = st.columns(3, gap="medium")
        with extra_one[0]:
            seats = st.number_input(
                "Seating Capacity",
                min_value=1,
                max_value=20,
                value=int(fixed_specs["seats"]),
                step=1,
                disabled=True,
                key="fixed_seats",
            )
        with extra_one[1]:
            engine = st.number_input(
                "Engine (CC)",
                min_value=0.0,
                max_value=10000.0,
                value=float(fixed_specs["engine"]),
                disabled=True,
                key="fixed_engine",
            )
        with extra_one[2]:
            max_power = st.number_input(
                "Maximum Power (BHP)",
                min_value=0.0,
                max_value=2000.0,
                value=float(fixed_specs["max_power"]),
                disabled=True,
                key="fixed_max_power",
            )

        extra_two = st.columns(3, gap="medium")
        with extra_two[0]:
            mileage = st.number_input(
                "Mileage (km/l)",
                min_value=0.0,
                max_value=100.0,
                value=float(fixed_specs["mileage"]),
                disabled=True,
                key="fixed_mileage",
            )
        with extra_two[1]:
            torque = st.number_input(
                "Torque (Nm)",
                min_value=0.0,
                max_value=3000.0,
                value=float(fixed_specs["torque"]),
                disabled=True,
                key="fixed_torque",
            )
        with extra_two[2]:
            owner = st.selectbox(
                "Previous Owners",
                sorted(VALID_CATEGORIES["owner"]),
                index=default_category("owner", "First Owner"),
                key="owner",
            )

        seller_type = st.selectbox(
            "Seller Type",
            sorted(VALID_CATEGORIES["seller_type"]),
            index=default_category("seller_type", "Individual"),
            key="seller_type",
        )

        if spec_fallbacks:
            st.info(
                "Some factory specifications were missing for this exact dataset selection. "
                "For those fields only, the displayed value uses the available dataset median: "
                + ", ".join(spec_fallbacks)
                + "."
            )

        submitted = st.button(
            "✧   Predict Price",
            use_container_width=True,
            type="primary",
        )

    # Run the trained model using the authenticated specifications selected above.
    # Model/variant is used to retrieve compatible dataset specifications; it is
    # not yet a direct feature in the current trained pipeline.
    if submitted:
        vehicle_input = {
            "year": int(year),
            "km_driven": int(km_driven),
            "mileage": float(mileage),
            "engine": float(engine),
            "max_power": float(max_power),
            "torque": float(torque),
            "seats": int(seats),
            "brand": brand,
            "fuel": fuel,
            "seller_type": seller_type,
            "transmission": transmission,
            "owner": owner,
        }

        try:
            prediction = float(predict_car_price(vehicle_input))
            if pd.isna(prediction) or prediction < 0:
                raise ValueError("The model returned an invalid price.")

            st.session_state["prediction_result"] = prediction
            st.session_state["submitted_vehicle"] = vehicle_input.copy()
            st.session_state["submitted_vehicle"]["model_variant"] = model_variant
            st.session_state["submitted_model_variant"] = model_variant.strip()

            history = st.session_state.setdefault("prediction_history", [])
            history.insert(
                0,
                {
                    "Predicted price": money_inr(prediction),
                    "Brand": brand,
                    "Model / variant": model_variant.strip() or "Not specified",
                    "Year": int(year),
                    "Kilometres": int(km_driven),
                },
            )
            st.session_state["prediction_history"] = history[:20]

        except Exception as exc:
            st.session_state.pop("prediction_result", None)
            st.error(f"Prediction failed: {exc}")

    with result_col:
        has_prediction = "prediction_result" in st.session_state
        current_price = st.session_state.get("prediction_result")
        current_vehicle = st.session_state.get("submitted_vehicle", {})

        if has_prediction:
            price_html = (
                f'<span class="currency">₹</span> '
                f'{html.escape(f"{current_price / 100000:.2f} Lakh")}'
            )
            result_label = "Prediction generated"
            result_caption = "Estimated market value"
            input_count = "12 model features"
            range_text = "INR · Indian market"
            footnote = (
                "This is a machine-learning estimate, not a guaranteed selling price. "
                "Actual resale value depends on condition, service history, location and demand."
            )
        else:
            price_html = '<span style="color:#A79EB8;font-size:25px;">Awaiting prediction</span>'
            result_label = "Ready when you are"
            result_caption = "Your estimated market value will appear here"
            input_count = "12 model features"
            range_text = "INR · Indian market"
            footnote = (
                "Complete the vehicle details and select Predict Price. "
                "The result will be generated by the trained regression pipeline."
            )

        st.html(
    f"""
    <div class="result-card">
        <div class="result-heading">
            <div class="result-heading-icon">◈</div>
            <div>Predicted Price</div>
        </div>
        <div class="result-pill">✦ &nbsp; {html.escape(result_label)}</div>
        <div class="result-price">{price_html}</div>
        <div class="result-caption">{html.escape(result_caption)}</div>
        <div class="chart-wrap" role="img" aria-label="Decorative illustrative graphic, not a market forecast">
            <div class="chart-area"></div>
            <div class="chart-line"></div>
            <div class="chart-dot"></div>
        </div>
        <div class="result-stats">
            <div class="result-stat">
                <span class="result-stat-icon">◉</span>
                <div class="result-stat-label">Prediction inputs</div>
                <div class="result-stat-value">{html.escape(input_count)}</div>
            </div>
            <div class="result-stat">
                <span class="result-stat-icon">↗</span>
                <div class="result-stat-label">Market dataset</div>
                <div class="result-stat-value">{html.escape(range_text)}</div>
            </div>
        </div>
        <div class="result-footnote">{html.escape(footnote)}<br><span style="color:#9b8060;">The line graphic is decorative and does not represent a market forecast.</span></div>
    </div>
    """
    )

        if has_prediction:
            st.markdown(
                f"""
                <div style="margin-top:10px;color:#928AA4;font-size:9px;line-height:1.6;">
                    Vehicle: {html.escape(str(current_vehicle.get("brand", "")))} ·
                    {current_vehicle.get("year", "")} ·
                    {html.escape(str(current_vehicle.get("fuel", "")))} ·
                    {current_vehicle.get("km_driven", 0):,} km
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    feature_columns = st.columns(3, gap="medium")
    feature_data = [
        ("▦", "AI-Powered", "Machine learning model"),
        ("◎", "Data-driven", "Trained on used-car records"),
        ("ϟ", "Instant", "Get results in seconds"),
    ]

    for column, (icon, title, description) in zip(feature_columns, feature_data):
        with column:
            st.markdown(
                f"""
                <div class="feature-card">
                    <div class="feature-icon">{icon}</div>
                    <div>
                        <div class="feature-title">{title}</div>
                        <div class="feature-copy">{description}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if has_prediction:
        st.write("")
        with st.expander("View the exact specifications used for this prediction"):
            st.json(st.session_state["submitted_vehicle"])


# ============================================================
# EXPLORE DATA PAGE
# ============================================================

elif page.startswith("▥"):
    st.markdown(
        """
        <div class="section-title">Explore the dataset</div>
        <div class="section-copy">
            Explore historical vehicle records used during this project.
            These are dataset examples, not live cars currently listed for sale.
        </div>
        """,
        unsafe_allow_html=True,
    )

    metric_cols = st.columns(3, gap="medium")
    for col, label, value in zip(
        metric_cols,
        ["Dataset records", "Vehicle brands", "Price median"],
        [
            f"{len(df):,}",
            f"{df['brand_display'].nunique():,}",
            money_inr(df["selling_price"].median()),
        ],
    ):
        with col:
            st.markdown(
                f"""
                <div class="feature-card" style="display:block;">
                    <div class="feature-copy">{label}</div>
                    <div class="feature-title" style="font-size:20px;margin-top:7px;">{html.escape(value)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    filter_col, table_col = st.columns([.8, 2.2], gap="large")

    with filter_col:
        st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
        st.markdown("**FILTER RECORDS**")
        brand_options = ["All brands"] + sorted(df["brand_display"].dropna().unique().tolist())
        selected_brand = st.selectbox("Brand", brand_options)
        year_options = ["All years"] + sorted(
            pd.to_numeric(df["year"], errors="coerce").dropna().astype(int).unique().tolist(),
            reverse=True,
        )
        selected_year = st.selectbox("Year", year_options)
        price_min = int(df["selling_price"].min())
        price_max = int(df["selling_price"].max())
        selected_range = st.slider(
            "Selling price range",
            min_value=price_min,
            max_value=price_max,
            value=(price_min, price_max),
            step=max(1000, (price_max - price_min) // 100),
            format="₹%d",
        )
        st.markdown("</div>", unsafe_allow_html=True)

    filtered = df.copy()
    if selected_brand != "All brands":
        filtered = filtered[filtered["brand_display"] == selected_brand]
    if selected_year != "All years":
        filtered = filtered[filtered["year"] == int(selected_year)]
    filtered = filtered[filtered["selling_price"].between(*selected_range)]

    with table_col:
        st.markdown(
            f'<div class="section-copy" style="margin:4px 0 10px;">'
            f'{len(filtered):,} matching historical records</div>',
            unsafe_allow_html=True,
        )
        st.dataframe(
            filtered[
                ["name", "year", "selling_price", "km_driven", "fuel", "transmission", "owner"]
            ].rename(
                columns={
                    "name": "Vehicle",
                    "year": "Year",
                    "selling_price": "Selling price (₹)",
                    "km_driven": "Kilometres",
                    "fuel": "Fuel",
                    "transmission": "Transmission",
                    "owner": "Ownership",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )


# ============================================================
# MODEL INSIGHTS PAGE
# ============================================================

elif page.startswith("⌘"):
    st.markdown(
        """
        <div class="section-title">Model insights</div>
        <div class="section-copy">
            A transparent overview of the data and model design behind AUTOVAL.
        </div>
        """,
        unsafe_allow_html=True,
    )

    insight_cols = st.columns(3, gap="medium")
    insight_values = [
        ("Training data", f"{len(df):,} cleaned records"),
        ("Target variable", "Selling price"),
        ("Prediction type", "Regression"),
    ]
    for col, (label, value) in zip(insight_cols, insight_values):
        with col:
            st.markdown(
                f"""
                <div class="feature-card" style="display:block;">
                    <div class="feature-copy">{label}</div>
                    <div class="feature-title" style="font-size:17px;margin-top:7px;">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    st.markdown(
        """
        <div class="dark-panel">
            <div class="form-title">Features supplied to the model</div>
            <div class="section-copy" style="margin-top:8px;">
                Year, kilometres driven, mileage, engine capacity, maximum power,
                torque, seating capacity, brand, fuel type, seller type,
                transmission and ownership history.
            </div>
            <div class="section-copy" style="margin-top:12px;">
                The prediction pipeline performs missing-value imputation,
                numerical scaling and categorical encoding before generating
                the estimated selling price.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    st.markdown(
        """
        <div class="dark-panel">
            <div class="form-title">Important model limitations</div>
            <div class="section-copy" style="margin-top:8px;">
                The current model does not directly evaluate physical condition,
                accident history, service records, registration location, insurance
                status, modifications or real-time listings. Vehicle model/variant
                text is descriptive only and is not a separate model input.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# MY PREDICTIONS PAGE
# ============================================================

elif page.startswith("◷"):
    st.markdown(
        """
        <div class="section-title">My predictions</div>
        <div class="section-copy">
            Predictions generated during this browser session.
        </div>
        """,
        unsafe_allow_html=True,
    )

    history = st.session_state.get("prediction_history", [])
    if history:
        st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)
        if st.button("Clear session history", type="secondary"):
            st.session_state["prediction_history"] = []
            st.rerun()
    else:
        st.info("No predictions yet. Generate a vehicle estimate from Predict Price.")


# ============================================================
# ABOUT PAGE
# ============================================================

else:
    st.markdown(
        """
        <div class="section-title">About AUTOVAL</div>
        <div class="section-copy">
            AUTOVAL is an AI-assisted used-car valuation project built to estimate
            vehicle resale prices from structured vehicle specifications.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    st.markdown(
        """
        <div class="dark-panel">
            <div class="form-title">How it works</div>
            <div class="section-copy" style="margin-top:9px;">
                Vehicle details are passed through a preprocessing pipeline and
                a trained regression model. The model returns an estimated selling
                price based on patterns learned from the cleaned Indian used-car dataset.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    st.markdown(
        """
        <div class="dark-panel">
            <div class="form-title">Responsible use</div>
            <div class="section-copy" style="margin-top:9px;">
                An estimate is not a guaranteed selling price, certified appraisal,
                insurance settlement or dealer offer. Always consider a physical
                inspection and current local market conditions before making a purchase
                or sale decision.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        <strong style="color:#B8A6D8;letter-spacing:1px;">AUTOVAL</strong>
        &nbsp;·&nbsp; AI CAR PRICE PREDICTION<br>
        Built with Python · Streamlit · Scikit-learn<br>
        Estimates are informational and are not guaranteed market offers.
    </div>
    """,
    unsafe_allow_html=True,
)
