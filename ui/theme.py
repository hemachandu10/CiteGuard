"""CiteGuard Scientific Evidence Workspace design system (complete Light & Dark themes).

Uses centralized semantic CSS variables across every Streamlit container, input,
dropdown, tab, expander, uploader, alert, button, table, and custom card so no
blank white areas or unreadable dark-on-dark text remain in dark mode.
"""

from __future__ import annotations

import difflib
import html


PALETTE_LIGHT = {
    "bg": "#F5F7FB",
    "surface": "#FFFFFF",
    "surface_alt": "#EEF2F8",
    "text": "#172033",
    "muted": "#526078",
    "border": "#DCE3ED",
    "primary": "#1D4ED8",
    "primary_soft": "#EFF6FF",
    "accent": "#0E7490",
    "success": "#15803D",
    "warning": "#B45309",
    "danger": "#B91C1C",
    "conflict": "#6D28D9",
    "info": "#1D4ED8",
    "neutral": "#475569",
    "input_bg": "#FFFFFF",
    "hover": "#E6ECF5",
    "shadow": "0 1px 3px rgba(23, 32, 51, 0.06)",
    "color_scheme": "light",
}

PALETTE_DARK = {
    "bg": "#0B1220",
    "surface": "#111C2E",
    "surface_alt": "#19263A",
    "text": "#F1F5F9",
    "muted": "#B7C3D4",
    "border": "#2C3B50",
    "primary": "#60A5FA",
    "primary_soft": "#162A4A",
    "accent": "#22D3EE",
    "success": "#4ADE80",
    "warning": "#FBBF24",
    "danger": "#F87171",
    "conflict": "#A78BFA",
    "info": "#60A5FA",
    "neutral": "#94A3B8",
    "input_bg": "#0F1A2B",
    "hover": "#22334D",
    "shadow": "0 1px 4px rgba(0, 0, 0, 0.40)",
    "color_scheme": "dark",
}

VERDICT_COLORS = {
    "SUPPORTED": "#15803D",
    "CONTRADICTED": "#B91C1C",
    "PARTIALLY_SUPPORTED": "#C2410C",
    "INSUFFICIENT_EVIDENCE": "#B45309",
    "CONFLICTING_VERIFICATION": "#6D28D9",
    "SOURCE_UNAVAILABLE": "#475569",
    "NOT_EVALUATED": "#64748B",
    "HUMAN_REVIEW_REQUIRED": "#1D4ED8",
    "RETRIEVAL_FAILED": "#B91C1C",
    "EXTRACTION_FAILED": "#B91C1C",
}

CITEGUARD_LOGO_SVG = """<svg width="26" height="26" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <rect x="2" y="4" width="12" height="16" rx="2.5" stroke="currentColor" stroke-width="2"/>
  <line x1="5.5" y1="9" x2="10.5" y2="9" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
  <line x1="5.5" y1="13" x2="10.5" y2="13" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
  <path d="M14.5 14H19" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
  <circle cx="22" cy="14" r="4" stroke="currentColor" stroke-width="2"/>
  <path d="M20.3 14.1L21.5 15.3L23.8 12.8" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
</svg>"""


def build_theme_css(dark: bool = False) -> str:
    """Return complete semantic theme CSS for both Light and Dark modes."""
    p = PALETTE_DARK if dark else PALETTE_LIGHT
    primary_btn_bg = "#2563EB" if dark else p["primary"]
    primary_btn_hover = "#1D4ED8" if dark else "#1E40AF"
    btn_text = "#FFFFFF"
    sec_btn_border = "#3B4F6B" if dark else p["border"]
    return f"""
<style>
  :root {{
    color-scheme: {p["color_scheme"]};
    --cg-bg: {p["bg"]};
    --cg-surface: {p["surface"]};
    --cg-surface-alt: {p["surface_alt"]};
    --cg-text: {p["text"]};
    --cg-muted: {p["muted"]};
    --cg-border: {p["border"]};
    --cg-primary: {p["primary"]};
    --cg-primary-soft: {p["primary_soft"]};
    --cg-accent: {p["accent"]};
    --cg-success: {p["success"]};
    --cg-warning: {p["warning"]};
    --cg-danger: {p["danger"]};
    --cg-conflict: {p["conflict"]};
    --cg-input-bg: {p["input_bg"]};
    --cg-hover: {p["hover"]};
  }}

  /* Root & outer app containers — eliminates all white gutters in dark mode */
  html, body, .stApp,
  [data-testid="stAppViewContainer"],
  [data-testid="stMain"],
  [data-testid="stMainBlockContainer"],
  [data-testid="stHeader"],
  [data-testid="stToolbar"],
  [data-testid="stBottom"],
  [data-testid="stBottomBlockContainer"] {{
    background-color: {p["bg"]} !important;
    color: {p["text"]} !important;
  }}

  /* Global typography contrast */
  .stApp p, .stApp li, .stApp label, .stApp span,
  .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
  [data-testid="stMarkdownContainer"],
  [data-testid="stWidgetLabel"] label,
  [data-testid="stWidgetLabel"] p {{
    color: {p["text"]};
  }}
  .stApp [data-testid="stCaptionContainer"],
  .stApp [data-testid="stCaptionContainer"] p,
  .stApp small {{
    color: {p["muted"]} !important;
  }}
  .stApp a {{
    color: {p["primary"]} !important;
  }}
  .stApp hr {{
    border-color: {p["border"]} !important;
  }}

  /* Sidebar */
  section[data-testid="stSidebar"],
  section[data-testid="stSidebar"] > div {{
    background-color: {p["surface"]} !important;
    color: {p["text"]} !important;
    border-right: 1px solid {p["border"]} !important;
  }}

  /* Distinctive Editorial Header (restrained, scientific, non-gradient) */
  .cg-workspace-header {{
    background: {p["surface"]};
    border: 1px solid {p["border"]};
    border-left: 4px solid {p["primary"]};
    border-radius: 10px;
    padding: 1.25rem 1.5rem;
    box-shadow: {p["shadow"]};
    margin-bottom: 1rem;
  }}
  .cg-workspace-kicker {{
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: {p["primary"]};
    margin-bottom: 0.3rem;
  }}
  .cg-workspace-title {{
    margin: 0;
    font-size: 1.65rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: {p["text"]};
    display: flex;
    align-items: center;
    gap: 0.55rem;
  }}
  .cg-workspace-sub {{
    margin: 0.35rem 0 0 0;
    font-size: 0.94rem;
    color: {p["muted"]};
    max-width: 780px;
  }}

  /* 7-step visual evidence workflow strip */
  .cg-workflow {{
    display: grid;
    grid-template-columns: repeat(7, minmax(0, 1fr));
    gap: 0.45rem;
    margin-bottom: 1.1rem;
  }}
  .cg-step {{
    background: {p["surface"]};
    border: 1px solid {p["border"]};
    border-radius: 8px;
    padding: 0.48rem 0.55rem;
    font-size: 0.74rem;
    color: {p["muted"]};
    line-height: 1.25;
  }}
  .cg-step strong {{
    display: block;
    color: {p["text"]};
    font-size: 0.76rem;
    margin-bottom: 0.1rem;
  }}

  /* Sidebar brand & cards */
  .cg-brand {{
    display: flex;
    align-items: center;
    gap: 0.55rem;
    color: {p["text"]};
    padding: 0.25rem 0 0.75rem 0;
    border-bottom: 1px solid {p["border"]};
    margin-bottom: 0.9rem;
  }}
  .cg-brand-icon {{
    color: {p["primary"]};
    display: flex;
    align-items: center;
  }}
  .cg-brand-title {{
    font-size: 1.12rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    line-height: 1.1;
    color: {p["text"]};
  }}
  .cg-brand-sub {{
    font-size: 0.72rem;
    color: {p["muted"]};
    margin-top: 0.1rem;
  }}
  .cg-side-card {{
    background: {p["surface_alt"]};
    border: 1px solid {p["border"]};
    border-radius: 8px;
    padding: 0.7rem 0.85rem;
    font-size: 0.82rem;
    color: {p["text"]};
    margin-bottom: 0.8rem;
  }}

  /* Metric cards */
  div[data-testid="stMetric"] {{
    background: {p["surface"]} !important;
    border: 1px solid {p["border"]} !important;
    border-radius: 10px !important;
    padding: 0.8rem 0.95rem !important;
    box-shadow: {p["shadow"]} !important;
  }}
  div[data-testid="stMetricLabel"],
  div[data-testid="stMetricLabel"] p {{
    color: {p["muted"]} !important;
    font-weight: 600 !important;
    font-size: 0.80rem !important;
  }}
  div[data-testid="stMetricValue"],
  div[data-testid="stMetricValue"] div {{
    color: {p["text"]} !important;
    font-weight: 700 !important;
  }}

  /* Expanders (both header and expanded content panel!) */
  div[data-testid="stExpander"] {{
    background: {p["surface"]} !important;
    border: 1px solid {p["border"]} !important;
    border-radius: 10px !important;
    box-shadow: {p["shadow"]} !important;
    margin-bottom: 0.5rem !important;
  }}
  div[data-testid="stExpander"] summary,
  div[data-testid="stExpander"] summary:hover {{
    background: {p["surface"]} !important;
    color: {p["text"]} !important;
    border-radius: 10px !important;
  }}
  div[data-testid="stExpanderDetails"] {{
    background: {p["surface"]} !important;
    color: {p["text"]} !important;
    border-top: 1px solid {p["border"]} !important;
  }}

  /* Tabs */
  div[data-testid="stTabs"] [data-baseweb="tab-list"] {{
    background: transparent !important;
    border-bottom: 1px solid {p["border"]} !important;
    gap: 0.25rem;
  }}
  button[data-baseweb="tab"] {{
    background: transparent !important;
    color: {p["muted"]} !important;
    font-weight: 600 !important;
    border-radius: 8px 8px 0 0 !important;
    padding: 0.5rem 0.85rem !important;
  }}
  button[data-baseweb="tab"]:hover {{
    background: {p["hover"]} !important;
    color: {p["text"]} !important;
  }}
  button[data-baseweb="tab"][aria-selected="true"] {{
    color: {p["primary"]} !important;
    background: {p["primary_soft"]} !important;
    border-bottom: 2px solid {p["primary"]} !important;
  }}

  /* Inputs, textareas, number inputs, selectboxes & React-portal dropdown menus */
  .stTextInput input,
  .stTextArea textarea,
  .stNumberInput input,
  div[data-baseweb="input"],
  div[data-baseweb="input"] > div,
  div[data-baseweb="textarea"],
  div[data-baseweb="textarea"] > div,
  div[data-baseweb="select"],
  div[data-baseweb="select"] > div,
  div[data-baseweb="select"] > div > div,
  div[data-baseweb="select"] input {{
    background-color: {p["input_bg"]} !important;
    color: {p["text"]} !important;
    -webkit-text-fill-color: {p["text"]} !important;
    border-color: {p["border"]} !important;
  }}
  div[data-baseweb="select"] > div {{
    border: 1px solid {p["border"]} !important;
    border-radius: 8px !important;
  }}
  div[data-baseweb="select"] > div:hover,
  div[data-baseweb="select"] > div:focus-within {{
    border-color: {p["primary"]} !important;
  }}
  div[data-baseweb="select"] span,
  div[data-baseweb="select"] div[value] {{
    color: {p["text"]} !important;
    -webkit-text-fill-color: {p["text"]} !important;
  }}
  div[data-baseweb="select"] svg {{
    fill: {p["muted"]} !important;
    color: {p["muted"]} !important;
  }}
  div[data-baseweb="select"] input::placeholder,
  .stTextInput input::placeholder,
  .stTextArea textarea::placeholder {{
    color: {p["muted"]} !important;
    -webkit-text-fill-color: {p["muted"]} !important;
    opacity: 0.9 !important;
  }}
  .stTextInput input:disabled,
  .stTextArea textarea:disabled,
  .stNumberInput input:disabled,
  div[data-baseweb="select"][aria-disabled="true"] > div {{
    background-color: {p["surface_alt"]} !important;
    color: {p["muted"]} !important;
    -webkit-text-fill-color: {p["muted"]} !important;
  }}
  /* Open dropdown menu (rendered in body portal outside .stApp) */
  div[data-baseweb="popover"],
  div[data-baseweb="popover"] > div,
  div[data-baseweb="popover"] > div > div,
  div[data-baseweb="popover"] ul,
  ul[role="listbox"],
  div[role="listbox"],
  div[data-testid="stSelectboxVirtualDropdown"] {{
    background-color: {p["surface"]} !important;
    border-color: {p["border"]} !important;
    color: {p["text"]} !important;
  }}
  div[data-baseweb="popover"] {{
    border: 1px solid {p["border"]} !important;
    border-radius: 8px !important;
  }}
  li[role="option"],
  li[role="option"] *,
  div[role="option"],
  div[role="option"] * {{
    background-color: {p["surface"]} !important;
    color: {p["text"]} !important;
    -webkit-text-fill-color: {p["text"]} !important;
  }}
  li[role="option"]:hover,
  li[role="option"]:hover *,
  li[role="option"][aria-selected="true"],
  li[role="option"][aria-selected="true"] *,
  div[role="option"]:hover,
  div[role="option"]:hover *,
  div[role="option"][aria-selected="true"],
  div[role="option"][aria-selected="true"] * {{
    background-color: {p["hover"]} !important;
    color: {p["text"]} !important;
    -webkit-text-fill-color: {p["text"]} !important;
  }}

  /* File uploader */
  div[data-testid="stFileUploader"],
  section[data-testid="stFileUploaderDropzone"] {{
    background-color: {p["surface"]} !important;
    color: {p["text"]} !important;
    border: 1.5px dashed {p["border"]} !important;
    border-radius: 10px !important;
  }}
  section[data-testid="stFileUploaderDropzone"]:hover {{
    border-color: {p["primary"]} !important;
    background-color: {p["primary_soft"]} !important;
  }}
  section[data-testid="stFileUploaderDropzone"] small,
  section[data-testid="stFileUploaderDropzone"] span,
  section[data-testid="stFileUploaderDropzone"] div {{
    color: {p["text"]} !important;
  }}

  /* Buttons — covers Streamlit 1.69 (stBaseButton-*) and legacy (baseButton-*),
     secondary, tertiary, primary, download, form submit, uploader Browse, sidebar,
     and nested label/icon elements (p, span, div, svg). */
  button[kind="secondary"],
  button[kind="tertiary"],
  button[data-testid="stBaseButton-secondary"],
  button[data-testid="baseButton-secondary"],
  button[data-testid="stBaseButton-secondaryFormSubmit"],
  button[data-testid="baseButton-secondaryFormSubmit"],
  div[data-testid="stDownloadButton"] button,
  div[data-testid="stFormSubmitButton"] button,
  section[data-testid="stFileUploaderDropzone"] button,
  section[data-testid="stSidebar"] button:not([kind="primary"]) {{
    background-color: {p["surface_alt"]} !important;
    color: {p["text"]} !important;
    border: 1px solid {sec_btn_border} !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
  }}
  button[kind="secondary"] p,
  button[kind="secondary"] span,
  button[kind="secondary"] div,
  button[kind="tertiary"] p,
  button[kind="tertiary"] span,
  button[data-testid="stBaseButton-secondary"] p,
  button[data-testid="stBaseButton-secondary"] span,
  button[data-testid="baseButton-secondary"] p,
  button[data-testid="baseButton-secondary"] span,
  div[data-testid="stDownloadButton"] button p,
  div[data-testid="stDownloadButton"] button span,
  div[data-testid="stDownloadButton"] button div,
  div[data-testid="stFormSubmitButton"] button p,
  div[data-testid="stFormSubmitButton"] button span,
  section[data-testid="stFileUploaderDropzone"] button p,
  section[data-testid="stFileUploaderDropzone"] button span,
  section[data-testid="stSidebar"] button:not([kind="primary"]) p,
  section[data-testid="stSidebar"] button:not([kind="primary"]) span {{
    color: {p["text"]} !important;
    -webkit-text-fill-color: {p["text"]} !important;
  }}
  button[kind="secondary"] svg,
  button[kind="tertiary"] svg,
  button[data-testid="stBaseButton-secondary"] svg,
  div[data-testid="stDownloadButton"] button svg,
  div[data-testid="stFormSubmitButton"] button svg,
  section[data-testid="stFileUploaderDropzone"] button svg {{
    fill: currentColor !important;
    color: {p["text"]} !important;
  }}
  button[kind="secondary"]:hover,
  button[kind="tertiary"]:hover,
  button[data-testid="stBaseButton-secondary"]:hover,
  button[data-testid="baseButton-secondary"]:hover,
  div[data-testid="stDownloadButton"] button:hover,
  div[data-testid="stFormSubmitButton"] button:hover,
  section[data-testid="stFileUploaderDropzone"] button:hover,
  section[data-testid="stSidebar"] button:not([kind="primary"]):hover {{
    background-color: {p["hover"]} !important;
    color: {p["text"]} !important;
    border-color: {p["primary"]} !important;
  }}
  button[kind="secondary"]:focus-visible,
  button[data-testid="stBaseButton-secondary"]:focus-visible,
  div[data-testid="stDownloadButton"] button:focus-visible,
  button[kind="primary"]:focus-visible {{
    outline: 2px solid {p["primary"]} !important;
    outline-offset: 2px !important;
  }}

  /* Primary buttons — high-contrast blue background with crisp white text/icons */
  button[kind="primary"],
  button[data-testid="stBaseButton-primary"],
  button[data-testid="baseButton-primary"],
  button[data-testid="stBaseButton-primaryFormSubmit"],
  button[data-testid="baseButton-primaryFormSubmit"] {{
    background: {primary_btn_bg} !important;
    color: {btn_text} !important;
    border: 1px solid {primary_btn_bg} !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
  }}
  button[kind="primary"] p,
  button[kind="primary"] span,
  button[kind="primary"] div,
  button[data-testid="stBaseButton-primary"] p,
  button[data-testid="stBaseButton-primary"] span,
  button[data-testid="baseButton-primary"] p,
  button[data-testid="baseButton-primary"] span {{
    color: {btn_text} !important;
    -webkit-text-fill-color: {btn_text} !important;
  }}
  button[kind="primary"] svg,
  button[data-testid="stBaseButton-primary"] svg {{
    fill: currentColor !important;
    color: {btn_text} !important;
  }}
  button[kind="primary"]:hover,
  button[kind="primary"]:active,
  button[data-testid="stBaseButton-primary"]:hover,
  button[data-testid="stBaseButton-primary"]:active {{
    background: {primary_btn_hover} !important;
    color: {btn_text} !important;
    border-color: {primary_btn_hover} !important;
  }}

  /* Disabled buttons — muted but clearly readable in both themes */
  button:disabled,
  button[kind="primary"]:disabled,
  button[kind="secondary"]:disabled,
  button[data-testid="stBaseButton-primary"]:disabled,
  button[data-testid="stBaseButton-secondary"]:disabled {{
    background: {p["surface_alt"]} !important;
    color: {p["muted"]} !important;
    border: 1px solid {p["border"]} !important;
    opacity: 0.78 !important;
    cursor: not-allowed !important;
  }}
  button:disabled p,
  button:disabled span,
  button:disabled div,
  button:disabled svg {{
    color: {p["muted"]} !important;
    -webkit-text-fill-color: {p["muted"]} !important;
    fill: currentColor !important;
  }}

  /* Alerts (success confirmation, Key Evidence info, warning, error) — full Streamlit 1.69 + BaseWeb coverage */
  div[data-testid="stAlert"],
  div[data-testid="stAlertContainer"],
  div[data-baseweb="notification"] {{
    background-color: {p["surface_alt"]} !important;
    color: {p["text"]} !important;
    border: 1px solid {p["border"]} !important;
    border-radius: 8px !important;
  }}
  div[data-testid="stAlert"] p,
  div[data-testid="stAlert"] span,
  div[data-testid="stAlert"] strong,
  div[data-testid="stAlert"] em,
  div[data-testid="stAlert"] div,
  div[data-baseweb="notification"] p,
  div[data-baseweb="notification"] span,
  div[data-baseweb="notification"] strong,
  div[data-baseweb="notification"] em,
  div[data-baseweb="notification"] div {{
    color: {p["text"]} !important;
    -webkit-text-fill-color: {p["text"]} !important;
  }}
  div[data-testid="stAlert"] a,
  div[data-baseweb="notification"] a {{
    color: {p["primary"]} !important;
    -webkit-text-fill-color: {p["primary"]} !important;
    text-decoration: underline !important;
  }}
  /* Distinct tinted backgrounds & left accent borders per alert severity */
  div[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]),
  div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {{
    background-color: {"#132A1F" if dark else "#F0FDF4"} !important;
    border-color: {p["success"]} !important;
    border-left: 4px solid {p["success"]} !important;
  }}
  div[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) svg {{
    fill: {p["success"]} !important;
    color: {p["success"]} !important;
  }}
  div[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]),
  div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {{
    background-color: {"#13233A" if dark else "#EFF6FF"} !important;
    border-color: {p["primary"]} !important;
    border-left: 4px solid {p["primary"]} !important;
  }}
  div[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) svg {{
    fill: {p["primary"]} !important;
    color: {p["primary"]} !important;
  }}
  div[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]),
  div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {{
    background-color: {"#2B2110" if dark else "#FFFBEB"} !important;
    border-color: {p["warning"]} !important;
    border-left: 4px solid {p["warning"]} !important;
  }}
  div[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) svg {{
    fill: {p["warning"]} !important;
    color: {p["warning"]} !important;
  }}
  div[data-testid="stAlert"]:has([data-testid="stAlertContentError"]),
  div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {{
    background-color: {"#2E1619" if dark else "#FEF2F2"} !important;
    border-color: {p["danger"]} !important;
    border-left: 4px solid {p["danger"]} !important;
  }}
  div[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) svg {{
    fill: {p["danger"]} !important;
    color: {p["danger"]} !important;
  }}
  /* Remove double inner tint inside nested alert wrappers */
  div[data-testid="stAlertContentSuccess"],
  div[data-testid="stAlertContentInfo"],
  div[data-testid="stAlertContentWarning"],
  div[data-testid="stAlertContentError"] {{
    background-color: transparent !important;
  }}
  /* Nested bordered containers inside claim cards */
  div[data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: {p["surface"]} !important;
    border-color: {p["border"]} !important;
    color: {p["text"]} !important;
  }}

  /* Code blocks & inline code */
  .stApp code {{
    background-color: {p["surface_alt"]} !important;
    color: {p["text"]} !important;
    border: 1px solid {p["border"]} !important;
    border-radius: 4px !important;
    padding: 0.08rem 0.3rem !important;
  }}

  /* Tables & Dataframes */
  div[data-testid="stDataFrame"],
  div[data-testid="stTable"],
  table {{
    background-color: {p["surface"]} !important;
    color: {p["text"]} !important;
    border: 1px solid {p["border"]} !important;
    border-radius: 8px !important;
  }}

  /* Verdict pill badges */
  .cg-pill {{
    display: inline-block;
    padding: 0.16rem 0.6rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 700;
    color: #FFFFFF !important;
    margin-right: 0.3rem;
    letter-spacing: 0.01em;
  }}

  /* Inline diff highlight */
  .cg-diff-box {{
    background: {p["surface_alt"]};
    border: 1px solid {p["border"]};
    border-radius: 8px;
    padding: 0.7rem 0.85rem;
    font-size: 0.9rem;
    line-height: 1.55;
    margin-top: 0.4rem;
    color: {p["text"]};
  }}
  .cg-diff-del {{
    background: rgba(185, 28, 28, 0.2);
    color: {p["danger"]};
    text-decoration: line-through;
    padding: 0 3px;
    border-radius: 4px;
  }}
  .cg-diff-add {{
    background: rgba(21, 128, 61, 0.22);
    color: {p["success"]};
    font-weight: 600;
    padding: 0 3px;
    border-radius: 4px;
  }}

  /* Responsive tablet & mobile */
  @media (max-width: 960px) {{
    .cg-workflow {{ grid-template-columns: repeat(4, minmax(0, 1fr)); }}
  }}
  @media (max-width: 640px) {{
    .cg-workflow {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .cg-workspace-header {{ padding: 1rem 1.05rem; }}
    .cg-workspace-title {{ font-size: 1.35rem; }}
  }}
</style>
"""


def render_verdict_pill(status_key: str, label: str) -> str:
    """Return an HTML colored pill badge with readable white text in both themes."""
    color = VERDICT_COLORS.get(str(status_key), "#475569")
    return f'<span class="cg-pill" style="background:{color};">{html.escape(label)}</span>'


def render_inline_diff_html(original: str, suggested: str) -> str:
    """Highlight word-level additions/deletions safely between original & suggested sentences."""
    orig_words = (original or "").split()
    sugg_words = (suggested or "").split()
    sm = difflib.SequenceMatcher(a=orig_words, b=sugg_words)
    parts: list[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            parts.append(html.escape(" ".join(orig_words[i1:i2])))
        elif tag == "delete":
            parts.append(f'<span class="cg-diff-del">{html.escape(" ".join(orig_words[i1:i2]))}</span>')
        elif tag == "insert":
            parts.append(f'<span class="cg-diff-add">{html.escape(" ".join(sugg_words[j1:j2]))}</span>')
        elif tag == "replace":
            parts.append(f'<span class="cg-diff-del">{html.escape(" ".join(orig_words[i1:i2]))}</span>')
            parts.append(f'<span class="cg-diff-add">{html.escape(" ".join(sugg_words[j1:j2]))}</span>')
    return f'<div class="cg-diff-box">{" ".join(parts)}</div>'


def render_workflow_strip_html() -> str:
    """Render the concise 7-step Scientific Evidence Workspace journey."""
    steps = [
        ("1. Upload", "Add research PDF"),
        ("2. Extract", "Find factual claims"),
        ("3. Cite", "Map references"),
        ("4. Retrieve", "Locate evidence"),
        ("5. Verify", "Compare attributes"),
        ("6. Review", "Check disputes"),
        ("7. Report", "Export review"),
    ]
    cells = "".join(f'<div class="cg-step"><strong>{s}</strong>{d}</div>' for s, d in steps)
    return f'<div class="cg-workflow">{cells}</div>'
