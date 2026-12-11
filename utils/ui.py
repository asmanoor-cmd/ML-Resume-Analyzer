"""Shared UI theme (dark black & deep purple), cards, and Plotly chart styling."""

from html import escape
from typing import Optional

from PIL import Image
import plotly.graph_objects as go
import streamlit as st

from config import APP_NAME, LOGO_PATH


def _load_logo_image() -> Optional[Image.Image]:
    """Load the application logo safely if present."""
    if LOGO_PATH.exists():
        try:
            return Image.open(LOGO_PATH)
        except Exception:
            return None
    return None


def configure_page(page_title: str = "Candidate Screening") -> None:
    """Apply consistent Streamlit page config, dark-purple CSS, and minimal sidebar."""
    logo = _load_logo_image()
    st.set_page_config(
        page_title=f"{page_title} | {APP_NAME}",
        page_icon=logo if logo is not None else "🟣",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_custom_css()
    render_sidebar()


def inject_custom_css() -> None:
    """Inject dark black and deep purple glassmorphism styling with subtle animations."""
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

            :root {
                --bg-black: #050508;
                --bg-deep: #0B0616;
                --surface-card: rgba(17, 10, 31, 0.78);
                --surface-input: #0D0718;
                --border-purple: rgba(168, 85, 247, 0.30);
                --border-purple-hover: rgba(192, 132, 252, 0.65);
                --purple-main: #9333EA;
                --purple-bright: #C084FC;
                --purple-soft: #E9D5FF;
                --text-primary: #F8FAFC;
                --text-secondary: #A1A1AA;
                --success: #10B981;
                --danger: #F43F5E;
            }

            html, body, [class*="css"] {
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            }

            .stApp {
                background:
                    radial-gradient(circle at 12% 8%, rgba(147, 51, 234, 0.22) 0%, transparent 42%),
                    radial-gradient(circle at 88% 12%, rgba(126, 34, 206, 0.18) 0%, transparent 40%),
                    radial-gradient(circle at 50% 96%, rgba(88, 28, 135, 0.18) 0%, transparent 46%),
                    linear-gradient(165deg, #040407 0%, #090512 52%, #120822 100%) !important;
                color: var(--text-primary);
            }

            .block-container {
                padding-top: 2rem;
                padding-bottom: 3rem;
                max-width: 1180px;
            }

            [data-testid="stSidebarNav"] {
                display: none !important;
            }

            section[data-testid="stSidebar"] {
                background: linear-gradient(180deg, #06040C 0%, #110820 100%) !important;
                border-right: 1px solid var(--border-purple) !important;
            }

            h1, h2, h3, h4, p, label, span {
                color: var(--text-primary);
            }

            /* Hero Banner */
            .hero-card {
                background: linear-gradient(135deg, rgba(18, 10, 34, 0.88) 0%, rgba(46, 16, 84, 0.72) 100%);
                backdrop-filter: blur(16px);
                -webkit-backdrop-filter: blur(16px);
                border: 1px solid rgba(168, 85, 247, 0.42);
                border-radius: 20px;
                padding: 1.75rem 2rem;
                margin-bottom: 1.5rem;
                box-shadow: 0 18px 42px rgba(4, 2, 10, 0.72), inset 0 1px 0 rgba(255, 255, 255, 0.07);
                animation: fadeSlideIn 0.45s ease-out;
            }

            .hero-eyebrow {
                display: inline-block;
                font-size: 0.74rem;
                font-weight: 700;
                letter-spacing: 0.1em;
                text-transform: uppercase;
                color: var(--purple-soft);
                background: rgba(147, 51, 234, 0.22);
                border: 1px solid rgba(192, 132, 252, 0.42);
                padding: 0.28rem 0.8rem;
                border-radius: 999px;
                margin-bottom: 0.75rem;
            }

            .hero-title {
                font-size: 2.15rem;
                font-weight: 800;
                line-height: 1.15;
                margin: 0 0 0.45rem 0;
                background: linear-gradient(90deg, #FFFFFF 0%, #E9D5FF 48%, #A855F7 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }

            .hero-subtitle {
                color: #CBD5E1;
                font-size: 1rem;
                line-height: 1.55;
                margin: 0;
                max-width: 820px;
            }

            /* KPI & Summary Cards */
            .kpi-card {
                background: var(--surface-card);
                backdrop-filter: blur(14px);
                -webkit-backdrop-filter: blur(14px);
                border: 1px solid var(--border-purple);
                border-radius: 16px;
                padding: 1.15rem 1.25rem;
                transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
                box-shadow: 0 10px 26px rgba(3, 2, 10, 0.48);
                height: 100%;
                animation: fadeSlideIn 0.4s ease-out;
            }

            .kpi-card:hover {
                transform: translateY(-3px);
                border-color: var(--border-purple-hover);
                box-shadow: 0 14px 32px rgba(147, 51, 234, 0.22);
            }

            .kpi-label {
                font-size: 0.76rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: var(--text-secondary);
                margin-bottom: 0.4rem;
            }

            .kpi-value {
                font-size: 1.85rem;
                font-weight: 800;
                line-height: 1.12;
                background: linear-gradient(90deg, #FFFFFF 0%, #C084FC 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                margin-bottom: 0.3rem;
            }

            .kpi-caption {
                font-size: 0.8rem;
                color: #A1A1AA;
            }

            /* Elegant Glass Panel */
            .glass-panel {
                background: var(--surface-card);
                backdrop-filter: blur(14px);
                -webkit-backdrop-filter: blur(14px);
                border: 1px solid var(--border-purple);
                border-radius: 16px;
                padding: 1.25rem 1.4rem;
                margin-bottom: 1rem;
                box-shadow: 0 10px 28px rgba(3, 2, 10, 0.42);
                transition: transform 0.2s ease, border-color 0.2s ease;
                animation: fadeSlideIn 0.4s ease-out;
            }

            .glass-panel:hover {
                border-color: var(--border-purple-hover);
            }

            /* Prediction Result Banners */
            .result-card {
                border-radius: 18px;
                padding: 1.5rem 1.75rem;
                margin: 1rem 0;
                backdrop-filter: blur(16px);
                animation: fadeSlideIn 0.38s ease-out;
            }

            .result-shortlisted {
                background: linear-gradient(135deg, rgba(16, 185, 129, 0.16) 0%, rgba(126, 34, 206, 0.22) 100%);
                border: 1px solid rgba(52, 211, 153, 0.55);
                box-shadow: 0 14px 36px rgba(16, 185, 129, 0.16);
            }

            .result-not-shortlisted {
                background: linear-gradient(135deg, rgba(244, 63, 94, 0.16) 0%, rgba(126, 34, 206, 0.20) 100%);
                border: 1px solid rgba(251, 113, 133, 0.55);
                box-shadow: 0 14px 36px rgba(244, 63, 94, 0.15);
            }

            .result-title {
                font-size: 1.55rem;
                font-weight: 800;
                margin-bottom: 0.35rem;
                color: #FFFFFF;
            }

            .result-sub {
                font-size: 0.96rem;
                color: #E2E8F0;
                line-height: 1.5;
            }

            /* Form & Inputs */
            div[data-testid="stForm"] {
                background: var(--surface-card) !important;
                border: 1px solid var(--border-purple) !important;
                border-radius: 18px !important;
                padding: 1.5rem 1.6rem 1.25rem 1.6rem !important;
                backdrop-filter: blur(14px);
                box-shadow: 0 12px 32px rgba(4, 2, 12, 0.5);
            }

            div[data-baseweb="input"] > div,
            div[data-baseweb="base-input"],
            div[data-baseweb="select"] > div {
                background-color: var(--surface-input) !important;
                color: #F8FAFC !important;
                border-color: rgba(168, 85, 247, 0.35) !important;
                border-radius: 10px !important;
            }

            input {
                color: #F8FAFC !important;
            }

            /* Deep Purple Gradient Buttons */
            .stButton > button,
            div[data-testid="stFormSubmitButton"] > button,
            .stDownloadButton > button {
                background: linear-gradient(135deg, #6D28D9 0%, #9333EA 52%, #7E22CE 100%) !important;
                color: #FFFFFF !important;
                border: 1px solid rgba(216, 180, 254, 0.35) !important;
                border-radius: 12px !important;
                font-weight: 600 !important;
                padding: 0.58rem 1.2rem !important;
                transition: transform 0.18s ease, box-shadow 0.18s ease !important;
            }

            .stButton > button:hover,
            div[data-testid="stFormSubmitButton"] > button:hover,
            .stDownloadButton > button:hover {
                transform: translateY(-2px);
                box-shadow: 0 10px 26px rgba(147, 51, 234, 0.45) !important;
            }

            /* Expander & Metric */
            div[data-testid="stExpander"] {
                background: rgba(14, 8, 26, 0.72) !important;
                border: 1px solid var(--border-purple) !important;
                border-radius: 14px !important;
            }

            div[data-testid="stMetric"] {
                background: var(--surface-card);
                border: 1px solid var(--border-purple);
                border-radius: 14px;
                padding: 0.85rem 1rem;
            }

            @keyframes fadeSlideIn {
                from { opacity: 0; transform: translateY(8px); }
                to { opacity: 1; transform: translateY(0); }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> None:
    """Render a minimal informational sidebar with brand and active ML model details."""
    with st.sidebar:
        logo = _load_logo_image()
        col_logo, col_brand = st.columns([1, 2.6], vertical_alignment="center")
        with col_logo:
            if logo is not None:
                st.image(logo, width=52)
            else:
                st.markdown("## 🟣")
        with col_brand:
            st.markdown(
                f"""
                <div style="line-height:1.2;">
                    <div style="font-weight:800;font-size:1.02rem;color:#F8FAFC;">{escape(APP_NAME)}</div>
                    <div style="font-size:0.74rem;color:#A1A1AA;margin-top:0.2rem;">Candidate Screening</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown(
            """
            <div class="glass-panel" style="padding:0.95rem 1rem;">
                <div style="font-size:0.72rem;font-weight:700;letter-spacing:0.08em;color:#D8B4FE;text-transform:uppercase;">
                    Trained ML Pipeline
                </div>
                <div style="font-size:0.88rem;font-weight:700;color:#F8FAFC;margin-top:0.3rem;">
                    XGBoost Classifier (Tuned)
                </div>
                <div style="font-size:0.77rem;color:#CBD5E1;margin-top:0.25rem;line-height:1.5;">
                    StandardScaler · 6 Features<br>
                    Test Accuracy: 90.67%<br>
                    Test F1 Score: 0.9337
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_hero(eyebrow: str, title: str, subtitle: str) -> None:
    """Render a dark-purple glassmorphism hero header."""
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-eyebrow">{escape(eyebrow)}</div>
            <h1 class="hero-title">{escape(title)}</h1>
            <p class="hero-subtitle">{escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, caption: str) -> None:
    """Render a dark-purple glassmorphism KPI card."""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{escape(label)}</div>
            <div class="kpi-value">{escape(value)}</div>
            <div class="kpi-caption">{escape(caption)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_plotly_theme(fig: go.Figure, height: int = 360) -> go.Figure:
    """Apply dark black & deep purple theme to Plotly charts."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(12, 8, 24, 0.65)",
        font=dict(family="Inter, sans-serif", color="#E2E8F0", size=12),
        height=height,
        margin=dict(l=24, r=24, t=48, b=24),
        legend=dict(
            bgcolor="rgba(16, 10, 30, 0.78)",
            bordercolor="rgba(168, 85, 247, 0.35)",
            borderwidth=1,
        ),
    )
    fig.update_xaxes(gridcolor="rgba(168, 85, 247, 0.14)", zerolinecolor="rgba(168, 85, 247, 0.25)")
    fig.update_yaxes(gridcolor="rgba(168, 85, 247, 0.14)", zerolinecolor="rgba(168, 85, 247, 0.25)")
    return fig
