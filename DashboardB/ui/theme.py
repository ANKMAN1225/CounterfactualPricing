from __future__ import annotations

from dataclasses import dataclass

import streamlit as st


TOKENS = {
    "light": {
        "bg": "#F8FAFC",
        "surface": "#FFFFFF",
        "surface_2": "#F1F5F9",
        "border": "#E2E8F0",
        "text": "#0F172A",
        "muted": "#64748B",
        "muted_2": "#94A3B8",
        "grid": "#EEF2F7",
        "primary": "#4F46E5",
        "primary_2": "#7C3AED",
        "success": "#059669",
        "danger": "#DC2626",
        "warning": "#D97706",
        "shadow": "0 1px 2px rgba(15, 23, 42, 0.06), 0 8px 24px rgba(15, 23, 42, 0.06)",
    },
    "dark": {
        "bg": "#0B1220",
        "surface": "#0F172A",
        "surface_2": "#111C33",
        "border": "rgba(148, 163, 184, 0.18)",
        "text": "#E2E8F0",
        "muted": "#94A3B8",
        "muted_2": "#64748B",
        "grid": "rgba(148, 163, 184, 0.12)",
        "primary": "#818CF8",
        "primary_2": "#A78BFA",
        "success": "#34D399",
        "danger": "#F87171",
        "warning": "#FBBF24",
        "shadow": "0 1px 2px rgba(0,0,0,0.30), 0 10px 30px rgba(0,0,0,0.28)",
    },
}


@dataclass(frozen=True)
class Theme:
    mode: str

    @property
    def t(self) -> dict:
        return TOKENS[self.mode]


def inject_css(theme: Theme) -> None:
    t = theme.t
    css = f"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

      :root {{
        --bg: {t["bg"]};
        --surface: {t["surface"]};
        --surface-2: {t["surface_2"]};
        --border: {t["border"]};
        --text: {t["text"]};
        --muted: {t["muted"]};
        --muted-2: {t["muted_2"]};
        --grid: {t["grid"]};
        --primary: {t["primary"]};
        --primary-2: {t["primary_2"]};
        --success: {t["success"]};
        --danger: {t["danger"]};
        --warning: {t["warning"]};
        --shadow: {t["shadow"]};
        --radius-lg: 16px;
        --radius-md: 12px;
        --radius-sm: 10px;
      }}

      html, body, [class*="css"] {{
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial;
        color: var(--text);
      }}
      .stApp {{ background: var(--bg); }}
      .block-container {{
        padding-top: 3.5rem;
        padding-bottom: 2rem;
        max-width: 1180px;
      }}

      section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, rgba(15, 23, 42, 0.98) 0%, rgba(15, 23, 42, 0.92) 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.12);
      }}
      section[data-testid="stSidebar"] * {{ color: #E2E8F0; }}
      section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{
        color: rgba(226,232,240,0.80);
      }}

      .card {{
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: var(--radius-lg);
        box-shadow: var(--shadow);
        padding: 16px 18px;
      }}
      .card-header {{
        display:flex; align-items:baseline; justify-content:space-between; gap:12px;
        margin-bottom:10px;
      }}
      .card-title {{
        font-size: 1.05rem; font-weight: 650; color: var(--text); margin:0;
      }}
      .card-subtitle {{
        font-size: 0.86rem; color: var(--muted); margin:0.2rem 0 0 0; line-height:1.4;
      }}

      .page-hero {{
        background: radial-gradient(1200px 480px at 20% -10%, rgba(79,70,229,0.35) 0%, rgba(124,58,237,0.18) 35%, rgba(0,0,0,0) 70%),
                    linear-gradient(180deg, rgba(15,23,42,0.00) 0%, rgba(15,23,42,0.00) 100%);
        border: 1px solid var(--border);
        border-radius: var(--radius-lg);
        padding: 18px 18px;
        margin-bottom: 16px;
        background-color: var(--surface);
        box-shadow: var(--shadow);
      }}
      .page-kicker {{ font-size:0.78rem; letter-spacing:0.08em; text-transform:uppercase; color:var(--muted); margin:0 0 6px 0; }}
      .page-title {{ font-size:1.9rem; font-weight:750; margin:0; color:var(--text); }}
      .page-desc {{ color:var(--muted); font-size:0.98rem; margin:6px 0 0 0; line-height:1.55; }}

      .kpi-grid {{ display:grid; grid-template-columns:repeat(6, minmax(0, 1fr)); gap:12px; }}
      @media (max-width: 1100px) {{ .kpi-grid {{ grid-template-columns:repeat(3, minmax(0, 1fr)); }} }}
      @media (max-width: 680px) {{ .kpi-grid {{ grid-template-columns:repeat(2, minmax(0, 1fr)); }} }}
      .kpi {{ background:var(--surface); border:1px solid var(--border); border-radius:14px; box-shadow:var(--shadow); padding:14px 14px; }}
      .kpi-top {{ display:flex; align-items:center; justify-content:space-between; gap:10px; margin-bottom:6px; }}
      .kpi-label {{ font-size:0.76rem; text-transform:uppercase; letter-spacing:0.08em; color:var(--muted); font-weight:600; margin:0; }}
      .kpi-icon {{
        width:30px; height:30px; border-radius:10px; display:grid; place-items:center;
        background: rgba(79,70,229,0.10); border:1px solid rgba(79,70,229,0.16); color: var(--primary); font-size:0.95rem;
      }}
      .kpi-value {{ font-size:1.55rem; font-weight:780; color:var(--text); margin:0; line-height:1.2; }}
      .kpi-delta {{ font-size:0.86rem; margin-top:4px; color:var(--muted); }}
      .delta-pos {{ color: var(--success); font-weight:650; }}
      .delta-neg {{ color: var(--danger); font-weight:650; }}
      .delta-neu {{ color: var(--muted); font-weight:600; }}

      .insight-grid {{ display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:12px; }}
      @media (max-width: 900px) {{ .insight-grid {{ grid-template-columns:repeat(1, minmax(0, 1fr)); }} }}
      .insight {{ border-radius:14px; padding:14px 14px; border:1px solid var(--border); background:var(--surface); box-shadow:var(--shadow); }}
      .insight-title {{ font-weight:700; margin:0 0 6px 0; color:var(--text); }}
      .insight-body {{ margin:0; color:var(--muted); line-height:1.55; font-size:0.92rem; }}

      .pill {{
        display:inline-flex; align-items:center; gap:6px;
        border-radius:999px; padding:4px 10px;
        font-size:0.78rem; font-weight:650;
        border:1px solid var(--border);
        color:var(--muted); background: rgba(148,163,184,0.10);
      }}
      .pill.good {{ color:var(--success); border-color: rgba(5,150,105,0.22); background: rgba(5,150,105,0.10); }}
      .pill.bad {{ color:var(--danger); border-color: rgba(220,38,38,0.22); background: rgba(220,38,38,0.10); }}

      .section {{ margin-top:18px; margin-bottom:10px; }}
      .section-kicker {{ font-size:0.78rem; letter-spacing:0.08em; text-transform:uppercase; color:var(--muted); margin:0 0 6px 0; }}
      .section-title {{ font-size:1.25rem; font-weight:740; margin:0; color:var(--text); }}
      .section-desc {{ margin:6px 0 0 0; color:var(--muted); line-height:1.55; font-size:0.95rem; }}

      .table-wrap {{
        border-radius: var(--radius-lg);
        overflow: hidden;
        border: 1px solid var(--border);
        box-shadow: var(--shadow);
        background: var(--surface);
        padding: 6px;
      }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

