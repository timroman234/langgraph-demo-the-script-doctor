"""ScriptState TypedDict with reducers for the LangGraph workflow.

This module demonstrates:
- TypedDict for structured state management
- Annotated reducers for list accumulation (messages)
- Clear state schema for educational purposes
"""

from typing import Annotated, TypedDict
import operator


class ScriptState(TypedDict):
    """State schema for the screenplay revision workflow.

    Attributes:
        messages: Accumulated log of all node outputs (Reducer demo - uses operator.add)
        draft: Current screenplay draft text
        style_guidelines: Genre-specific rules from RAG retrieval
        analysis_report: Metrics from tool execution (word count, pace, etc.)
        revision_count: Number of revision iterations completed
        scene_prompt: User's initial scene description
        selected_genre: Genre chosen by user (noir, comedy, drama, thriller)
        director_decision: Routing decision (continue/end) with reasoning
    """
    messages: Annotated[list[str], operator.add]  # Reducer: accumulates across node calls
    draft: str
    style_guidelines: str
    analysis_report: dict
    revision_count: int
    scene_prompt: str
    selected_genre: str
    director_decision: str


def create_initial_state(scene_prompt: str, genre: str) -> ScriptState:
    """Create a fresh ScriptState with initial values.

    Args:
        scene_prompt: User's description of the scene to generate
        genre: Selected genre (noir, comedy, drama, thriller)

    Returns:
        Initialized ScriptState ready for graph execution
    """
    return ScriptState(
        messages=[f"[SYSTEM] Starting screenplay revision for genre: {genre}"],
        draft="",
        style_guidelines="",
        analysis_report={},
        revision_count=0,
        scene_prompt=scene_prompt,
        selected_genre=genre,
        director_decision=""
    )
