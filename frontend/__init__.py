"""IBM Carbon-styled Streamlit frontend for Script Doctor.

This package provides:
- IBM Carbon Design styling for Streamlit apps
- LangGraph workflow integration with real-time streaming
- Observability components (state inspector, memory trace, graph map)
"""

from .components import (
    render_empty_state,
    render_health_indicator,
    render_tool_card,
)
from .config import FrontendConfig, config
from .styles import THEME, get_carbon_css

__all__ = [
    # Components
    "render_empty_state",
    "render_health_indicator",
    "render_tool_card",
    # Config
    "FrontendConfig",
    "config",
    # Styles
    "THEME",
    "get_carbon_css",
]
