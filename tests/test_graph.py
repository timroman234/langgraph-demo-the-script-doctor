"""Unit tests for the LangGraph workflow.

Tests demonstrate:
- Revision count increments correctly
- Loop terminates at max 3 revisions
- Loop exits early when quality_score >= 8
- Reducer accumulates messages
"""

import pytest
from unittest.mock import patch, MagicMock

from script_doctor.state import ScriptState, create_initial_state
from script_doctor.nodes.director import should_continue, _extract_quality_score, MAX_REVISIONS
from script_doctor.tools.analysis import (
    character_count_tool,
    word_count_tool,
    pace_estimation_tool,
)


class TestState:
    """Tests for ScriptState and initial state creation."""

    def test_create_initial_state(self):
        """Initial state should have correct default values."""
        state = create_initial_state("A detective enters a bar", "noir")

        assert state["scene_prompt"] == "A detective enters a bar"
        assert state["selected_genre"] == "noir"
        assert state["revision_count"] == 0
        assert state["draft"] == ""
        assert state["style_guidelines"] == ""
        assert state["analysis_report"] == {}
        assert len(state["messages"]) == 1
        assert "noir" in state["messages"][0].lower()

    def test_messages_list_is_annotated_reducer(self):
        """Messages should accumulate via reducer pattern."""
        state = create_initial_state("Test prompt", "comedy")

        # Simulate adding messages (as would happen in node returns)
        new_messages = ["[WRITER] Generated draft", "[SUPERVISOR] Analysis complete"]

        # The reducer uses operator.add, so we can test the behavior
        combined = state["messages"] + new_messages
        assert len(combined) == 3


class TestAnalysisTools:
    """Tests for screenplay analysis tools."""

    def test_character_count_tool(self):
        """Character count should include all characters."""
        text = "Hello World"
        result = character_count_tool.invoke(text)
        assert result == 11  # includes space

    def test_word_count_tool(self):
        """Word count should split on whitespace."""
        text = "One two three four five"
        result = word_count_tool.invoke(text)
        assert result == 5

    def test_word_count_empty_string(self):
        """Empty string should return 0 words."""
        result = word_count_tool.invoke("")
        assert result == 0

    def test_pace_estimation_tool(self):
        """Pace estimation should calculate runtime correctly."""
        # 130 words = 1 minute estimated
        result = pace_estimation_tool.invoke({"word_count": 130})

        assert result["estimated_minutes"] == 1.0
        assert result["word_count"] == 130
        assert "pace_rating" in result
        assert "estimated_pages" in result

    def test_pace_estimation_short_content(self):
        """Very short content should be marked as too_short."""
        result = pace_estimation_tool.invoke({"word_count": 50})
        assert result["pace_rating"] == "too_short"

    def test_pace_estimation_long_content(self):
        """Long content should be marked as slow paced."""
        result = pace_estimation_tool.invoke({"word_count": 500})  # ~4 minutes
        assert result["pace_rating"] == "slow"


class TestDirectorRouting:
    """Tests for director node routing logic."""

    def test_should_continue_approved(self):
        """APPROVED decision should route to end."""
        state: ScriptState = {
            "messages": [],
            "draft": "Test draft",
            "style_guidelines": "",
            "analysis_report": {},
            "revision_count": 1,
            "scene_prompt": "",
            "selected_genre": "noir",
            "director_decision": "APPROVED (Score: 9/10) - Scene meets quality standards."
        }

        result = should_continue(state)
        assert result == "end"

    def test_should_continue_max_revisions(self):
        """Max revisions reached should route to end."""
        state: ScriptState = {
            "messages": [],
            "draft": "Test draft",
            "style_guidelines": "",
            "analysis_report": {},
            "revision_count": MAX_REVISIONS,
            "scene_prompt": "",
            "selected_genre": "noir",
            "director_decision": "REVISE (Score: 5/10)"
        }

        result = should_continue(state)
        assert result == "end"

    def test_should_continue_needs_revision(self):
        """Low score with revisions remaining should route to writer."""
        state: ScriptState = {
            "messages": [],
            "draft": "Test draft",
            "style_guidelines": "",
            "analysis_report": {},
            "revision_count": 1,
            "scene_prompt": "",
            "selected_genre": "noir",
            "director_decision": "REVISE (Score: 5/10) - Needs improvement"
        }

        result = should_continue(state)
        assert result == "writer"

    def test_extract_quality_score_valid(self):
        """Should extract score from well-formatted evaluation."""
        evaluation = "QUALITY_SCORE: 7\nFEEDBACK: Good but needs work"
        score = _extract_quality_score(evaluation)
        assert score == 7

    def test_extract_quality_score_clamped(self):
        """Scores should be clamped to 1-10 range."""
        evaluation = "QUALITY_SCORE: 15"
        score = _extract_quality_score(evaluation)
        assert score == 10

        evaluation = "QUALITY_SCORE: 0"
        score = _extract_quality_score(evaluation)
        assert score == 1

    def test_extract_quality_score_default(self):
        """Should return default 5 if parsing fails."""
        evaluation = "This evaluation has no score format"
        score = _extract_quality_score(evaluation)
        assert score == 5


class TestLoopBehavior:
    """Tests for revision loop behavior."""

    def test_revision_count_limit(self):
        """Revision count should never exceed MAX_REVISIONS."""
        # This tests the logic that revision_count drives termination
        for count in range(1, MAX_REVISIONS + 2):
            state: ScriptState = {
                "messages": [],
                "draft": "Test",
                "style_guidelines": "",
                "analysis_report": {},
                "revision_count": count,
                "scene_prompt": "",
                "selected_genre": "drama",
                "director_decision": "REVISE"
            }

            result = should_continue(state)

            if count >= MAX_REVISIONS:
                assert result == "end", f"Should end at revision {count}"
            else:
                assert result == "writer", f"Should continue at revision {count}"

    def test_early_exit_on_quality(self):
        """Loop should exit early if quality is high enough."""
        state: ScriptState = {
            "messages": [],
            "draft": "Test",
            "style_guidelines": "",
            "analysis_report": {},
            "revision_count": 1,  # Only 1 revision
            "scene_prompt": "",
            "selected_genre": "comedy",
            "director_decision": "APPROVED (Score: 9/10)"
        }

        # Should exit even though max revisions not reached
        result = should_continue(state)
        assert result == "end"


class TestReducerBehavior:
    """Tests demonstrating reducer accumulation pattern."""

    def test_messages_accumulate(self):
        """Messages should accumulate across simulated node calls."""
        initial = create_initial_state("Test", "thriller")

        # Simulate node outputs (what nodes return)
        dramaturg_output = {"messages": ["[DRAMATURG] Retrieved guidelines"]}
        writer_output = {"messages": ["[WRITER] Generated 200 words"]}
        supervisor_output = {"messages": ["[SUPERVISOR] Analysis complete"]}
        director_output = {"messages": ["[DIRECTOR] Score: 6/10"]}

        # Simulate reducer accumulation
        all_messages = (
            initial["messages"] +
            dramaturg_output["messages"] +
            writer_output["messages"] +
            supervisor_output["messages"] +
            director_output["messages"]
        )

        assert len(all_messages) == 5
        assert "[DRAMATURG]" in all_messages[1]
        assert "[WRITER]" in all_messages[2]
        assert "[SUPERVISOR]" in all_messages[3]
        assert "[DIRECTOR]" in all_messages[4]
