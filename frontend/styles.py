"""IBM Carbon Design-inspired CSS styles for Streamlit frontends.

Provides a parameterized theme dict and a CSS generator function.
Override THEME values or pass a custom dict to get_carbon_css() to
customize colors and fonts.
"""

THEME: dict[str, str] = {
    "primary": "#0f62fe",
    "primary_hover": "#0353e9",
    "primary_active": "#002d9c",
    "bg_primary": "#ffffff",
    "bg_secondary": "#f4f4f4",
    "text_primary": "#161616",
    "text_secondary": "#525252",
    "text_helper": "#6f6f6f",
    "text_placeholder": "#a8a8a8",
    "border": "#e0e0e0",
    "success": "#24a148",
    "error": "#da1e28",
    "warning": "#f1c21b",
    "info": "#4589ff",
    "font_sans": "'IBM Plex Sans', sans-serif",
    "font_mono": "'IBM Plex Mono', monospace",
}


def get_carbon_css(theme: dict[str, str] | None = None) -> str:
    """Return a <style> block with IBM Carbon Design-inspired styles.

    Args:
        theme: Optional dict of theme overrides. Keys should match THEME.
               Missing keys fall back to defaults.
    """
    t = {**THEME, **(theme or {})}
    return f"""
    <style>
    /* IBM Plex fonts */
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

    /* Global font override */
    html, body, [class*="css"] {{
        font-family: {t["font_sans"]};
    }}

    /* Hide Streamlit chrome */
    #MainMenu {{visibility: hidden;}}
    header {{visibility: hidden;}}
    footer {{visibility: hidden;}}

    /* Reduce top padding on main content area */
    .stMainBlockContainer {{
        padding-top: 1.5rem !important;
    }}

    /* Main title */
    h1 {{
        font-family: {t["font_sans"]} !important;
        font-weight: 600 !important;
        color: {t["text_primary"]} !important;
        letter-spacing: -0.02em;
    }}

    /* Subtitle text */
    .subtitle {{
        font-family: {t["font_sans"]};
        font-size: 0.95rem;
        color: {t["text_secondary"]};
        margin-top: -0.8rem;
        margin-bottom: 1.5rem;
    }}

    /* Text input - Carbon underline style */
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea {{
        font-family: {t["font_sans"]} !important;
        border: none !important;
        border-bottom: 1px solid {t["border"]} !important;
        border-radius: 0 !important;
        background-color: {t["bg_secondary"]} !important;
        padding: 0.75rem !important;
        font-size: 0.95rem !important;
        color: {t["text_primary"]} !important;
    }}

    .stTextInput > div > div > input:focus,
    .stTextArea > div > div > textarea:focus {{
        border-bottom: 2px solid {t["primary"]} !important;
        box-shadow: none !important;
    }}

    /* Select box - Carbon style */
    .stSelectbox > div > div {{
        background-color: {t["bg_secondary"]} !important;
        border: none !important;
        border-bottom: 1px solid {t["border"]} !important;
        border-radius: 0 !important;
    }}

    /* Submit / Primary button - Carbon primary */
    .stButton > button[kind="primary"],
    .stFormSubmitButton > button {{
        font-family: {t["font_sans"]} !important;
        background-color: {t["primary"]} !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 0 !important;
        padding: 0.75rem 2rem !important;
        font-size: 0.875rem !important;
        font-weight: 500 !important;
        letter-spacing: 0.02em !important;
        min-height: 2.5rem !important;
    }}

    .stButton > button[kind="primary"]:hover,
    .stFormSubmitButton > button:hover {{
        background-color: {t["primary_hover"]} !important;
    }}

    /* Sidebar styling */
    section[data-testid="stSidebar"] {{
        background-color: {t["bg_secondary"]} !important;
        border-right: 1px solid {t["border"]};
    }}

    section[data-testid="stSidebar"] h2 {{
        font-family: {t["font_sans"]} !important;
        font-size: 0.75rem !important;
        font-weight: 600 !important;
        color: {t["text_secondary"]} !important;
        text-transform: uppercase !important;
        letter-spacing: 0.1em !important;
        margin-bottom: 0.75rem;
    }}

    /* Node status card */
    .node-status {{
        background-color: {t["bg_primary"]};
        border: 1px solid {t["border"]};
        border-left: 3px solid {t["primary"]};
        padding: 0.5rem 0.75rem;
        margin-bottom: 0.25rem;
        font-family: {t["font_mono"]};
        font-size: 0.75rem;
    }}

    .node-status.active {{
        border-left-color: {t["success"]};
        background-color: #f0fdf4;
    }}

    .node-status.completed {{
        border-left-color: {t["text_helper"]};
        opacity: 0.7;
    }}

    /* State inspector styles */
    .state-key {{
        font-family: {t["font_mono"]};
        font-size: 0.75rem;
        color: {t["primary"]};
        font-weight: 500;
    }}

    .state-value {{
        font-family: {t["font_mono"]};
        font-size: 0.7rem;
        color: {t["text_secondary"]};
        background-color: {t["bg_secondary"]};
        padding: 0.25rem 0.5rem;
        margin: 0.25rem 0;
        white-space: pre-wrap;
        word-break: break-word;
    }}

    /* Message trace styles */
    .message-trace {{
        font-family: {t["font_mono"]};
        font-size: 0.7rem;
        padding: 0.35rem 0.5rem;
        margin-bottom: 0.25rem;
        border-left: 2px solid {t["border"]};
    }}

    .message-trace.system {{
        border-left-color: {t["text_helper"]};
        color: {t["text_helper"]};
    }}

    .message-trace.dramaturg {{
        border-left-color: {t["info"]};
        color: {t["info"]};
    }}

    .message-trace.writer {{
        border-left-color: {t["success"]};
        color: {t["success"]};
    }}

    .message-trace.supervisor {{
        border-left-color: {t["warning"]};
        color: #8a6d3b;
    }}

    .message-trace.director {{
        border-left-color: {t["error"]};
        color: {t["error"]};
    }}

    /* Draft paper styling */
    .draft-paper {{
        background-color: {t["bg_primary"]};
        border: 1px solid {t["border"]};
        padding: 1.5rem 2rem;
        font-family: 'Courier New', monospace;
        font-size: 0.9rem;
        line-height: 1.6;
        white-space: pre-wrap;
        min-height: 300px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }}

    /* Health indicator */
    .health-indicator {{
        font-family: {t["font_sans"]};
        font-size: 0.75rem;
        color: {t["text_helper"]};
        padding: 0.5rem 0;
    }}

    .health-indicator .dot-ok {{
        color: {t["success"]};
    }}

    .health-indicator .dot-err {{
        color: {t["error"]};
    }}

    /* Expander styling */
    .streamlit-expanderHeader {{
        font-family: {t["font_sans"]} !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
    }}

    /* Divider */
    hr {{
        border: none;
        border-top: 1px solid {t["border"]};
        margin: 1rem 0;
    }}
    </style>
    """
