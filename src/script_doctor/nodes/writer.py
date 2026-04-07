"""Writer node for screenplay generation.

This module demonstrates:
- LLM integration with LangChain ChatOpenAI
- State updates with clear input/output patterns
- Message logging for observability
"""

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from script_doctor.state import ScriptState


def writer_node(state: ScriptState) -> dict:
    """Generate or revise the screenplay draft based on current state.

    The Writer node uses GPT-3.5-turbo to create screenplay content,
    incorporating style guidelines from the Dramaturg and feedback
    from the Director's evaluation.

    Args:
        state: Current ScriptState with scene_prompt, style_guidelines, etc.

    Returns:
        Dictionary with updated draft, incremented revision_count, and messages
    """
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)

    # Build the system prompt with style guidelines
    system_prompt = f"""You are a professional screenplay writer. Write compelling,
visual screenplay content in standard screenplay format.

GENRE: {state['selected_genre'].upper()}

STYLE GUIDELINES:
{state['style_guidelines'] or 'No specific guidelines provided yet.'}

SCREENPLAY FORMAT RULES:
- Scene headings: INT./EXT. LOCATION - TIME
- Action lines: Present tense, visual descriptions
- Character names: CENTERED AND CAPITALIZED
- Dialogue: Indented under character name
- Parentheticals: (brief action or tone)

Keep scenes focused and under 2 pages (approximately 500 words).
"""

    # Determine if this is initial generation or revision
    if state['revision_count'] == 0:
        user_prompt = f"""Write a screenplay scene based on this prompt:

{state['scene_prompt']}

Create a complete, engaging scene that showcases the {state['selected_genre']} genre."""
    else:
        # Get the director's feedback from the most recent decision
        feedback = state.get('director_decision', 'Please improve the scene.')
        user_prompt = f"""CURRENT DRAFT:
{state['draft']}

DIRECTOR'S FEEDBACK:
{feedback}

Please revise the screenplay scene, addressing the feedback while maintaining
the {state['selected_genre']} genre conventions. This is revision #{state['revision_count'] + 1}."""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ]

    response = llm.invoke(messages)
    new_draft = response.content

    # Create log message for observability
    revision_num = state['revision_count'] + 1
    log_message = f"[WRITER] Revision {revision_num}: Generated {len(new_draft.split())} words"

    return {
        "draft": new_draft,
        "revision_count": revision_num,
        "messages": [log_message]
    }
