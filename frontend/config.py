"""Frontend configuration for the Script Doctor Streamlit app."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root (one level up from frontend/)
_env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_env_path)


@dataclass
class FrontendConfig:
    """Configuration for the Streamlit frontend."""

    app_title: str = "Script Doctor"
    app_subtitle: str = "LangGraph Training Engine"
    page_icon: str = "\U0001F3AC"  # Movie clapper emoji
    input_placeholder: str = "Describe a scene to generate..."
    sidebar_title: str = "Agent Activity"
    request_timeout: float = 120.0

    # Available genres for selection
    genres: list[str] = field(default_factory=lambda: [
        "noir",
        "comedy",
        "drama",
        "thriller"
    ])

    # Example scene prompts shown in the empty state
    example_queries: list[str] = field(default_factory=lambda: [
        "A private detective meets a mysterious woman in a rain-soaked bar",
        "Two friends try to return a stolen llama to the zoo",
        "A father confesses a secret to his estranged daughter",
        "A journalist discovers they're being followed home"
    ])


config = FrontendConfig()
