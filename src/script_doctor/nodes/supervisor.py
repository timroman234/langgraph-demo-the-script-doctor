"""Supervisor node for screenplay analysis.

This module demonstrates:
- Tool execution within a LangGraph node
- Building structured reports from tool outputs
- State updates with analysis metrics
"""

from script_doctor.state import ScriptState
from script_doctor.tools.analysis import (
    character_count_tool,
    word_count_tool,
    pace_estimation_tool,
)


def supervisor_node(state: ScriptState) -> dict:
    """Analyze the current draft using screenplay metrics tools.

    The Supervisor executes analysis tools to gather quantitative
    metrics about the screenplay, building a report for the Director
    to use in evaluation.

    Args:
        state: Current ScriptState with draft text

    Returns:
        Dictionary with analysis_report and logged messages
    """
    draft = state['draft']

    if not draft:
        return {
            "analysis_report": {
                "error": "No draft to analyze",
                "word_count": 0,
                "character_count": 0,
                "pace": {}
            },
            "messages": ["[SUPERVISOR] No draft available for analysis"]
        }

    # Execute all analysis tools
    char_count = character_count_tool.invoke({"text": draft})
    word_count = word_count_tool.invoke({"text": draft})
    pace_metrics = pace_estimation_tool.invoke({"word_count": word_count})

    # Build the analysis report
    analysis_report = {
        "character_count": char_count,
        "word_count": word_count,
        "pace": pace_metrics,
        "revision_number": state['revision_count'],
        "genre": state['selected_genre']
    }

    # Create detailed log message
    log_message = (
        f"[SUPERVISOR] Analysis Complete - "
        f"Words: {word_count}, "
        f"Est. Runtime: {pace_metrics['estimated_minutes']} min, "
        f"Pace: {pace_metrics['pace_rating']}"
    )

    return {
        "analysis_report": analysis_report,
        "messages": [log_message]
    }
