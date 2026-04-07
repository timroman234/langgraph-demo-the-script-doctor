"""Director node for screenplay evaluation and routing.

This module demonstrates:
- LLM-based evaluation with structured output
- Conditional routing logic for LangGraph
- Quality scoring and feedback generation
"""

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from script_doctor.state import ScriptState


# Constants for routing decisions
MAX_REVISIONS = 3
QUALITY_THRESHOLD = 8


def director_node(state: ScriptState) -> dict:
    """Evaluate the screenplay and decide whether to continue revising.

    The Director uses GPT-4o to assess the screenplay quality and
    provide specific feedback. It implements the conditional routing
    logic for the revision loop.

    Routing Logic:
    - If quality_score >= 8 OR revision_count >= 3 → END
    - Otherwise → route to WRITER for revision

    Args:
        state: Current ScriptState with draft and analysis_report

    Returns:
        Dictionary with director_decision and messages
    """
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    system_prompt = f"""You are a film director evaluating a screenplay scene.

GENRE: {state['selected_genre'].upper()}

STYLE GUIDELINES:
{state['style_guidelines'] or 'Standard screenplay conventions.'}

Your task:
1. Rate the scene quality from 1-10
2. Provide specific, actionable feedback
3. Decide if the scene needs revision

Consider:
- Genre conventions and tone
- Visual storytelling
- Dialogue quality
- Pacing and structure
- Character development

ANALYSIS METRICS:
{state['analysis_report']}

Be constructive but demanding. Only scores of 8+ indicate the scene is ready."""

    user_prompt = f"""Evaluate this screenplay scene:

{state['draft']}

Provide your response in this exact format:
QUALITY_SCORE: [1-10]
FEEDBACK: [Specific feedback for improvement]
READY: [YES/NO]"""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ]

    response = llm.invoke(messages)
    evaluation = response.content

    # Parse the evaluation
    quality_score = _extract_quality_score(evaluation)
    should_end = quality_score >= QUALITY_THRESHOLD or state['revision_count'] >= MAX_REVISIONS

    # Build decision message
    if should_end:
        if quality_score >= QUALITY_THRESHOLD:
            decision = f"APPROVED (Score: {quality_score}/10) - Scene meets quality standards."
        else:
            decision = f"FINAL (Score: {quality_score}/10) - Maximum revisions reached."
        route = "end"
    else:
        decision = f"REVISE (Score: {quality_score}/10) - {evaluation}"
        route = "writer"

    log_message = (
        f"[DIRECTOR] Evaluation - Score: {quality_score}/10, "
        f"Revision: {state['revision_count']}/{MAX_REVISIONS}, "
        f"Decision: {route.upper()}"
    )

    return {
        "director_decision": decision,
        "messages": [log_message],
    }


def _extract_quality_score(evaluation: str) -> int:
    """Extract the quality score from the director's evaluation.

    Args:
        evaluation: Raw evaluation text from LLM

    Returns:
        Integer quality score (1-10), defaults to 5 if parsing fails
    """
    try:
        for line in evaluation.split('\n'):
            if 'QUALITY_SCORE' in line.upper():
                # Extract number from line like "QUALITY_SCORE: 7"
                parts = line.split(':')
                if len(parts) >= 2:
                    score_str = parts[1].strip().split()[0]
                    score = int(score_str)
                    return max(1, min(10, score))  # Clamp to 1-10
    except (ValueError, IndexError):
        pass
    return 5  # Default score if parsing fails


def should_continue(state: ScriptState) -> str:
    """Conditional edge function for routing after Director node.

    This function determines the next node based on the Director's
    evaluation and revision count.

    Args:
        state: Current ScriptState with director_decision

    Returns:
        "writer" to continue revising, or "end" to finish
    """
    decision = state.get('director_decision', '')
    revision_count = state.get('revision_count', 0)

    # Check for explicit approval
    if 'APPROVED' in decision.upper():
        return "end"

    # Check for maximum revisions
    if revision_count >= MAX_REVISIONS:
        return "end"

    # Check for explicit final decision
    if 'FINAL' in decision.upper():
        return "end"

    # Otherwise, continue revising
    return "writer"
