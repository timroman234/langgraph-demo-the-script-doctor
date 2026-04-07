"""Dramaturg node for RAG-based style guidance retrieval.

This module demonstrates:
- Vector database querying with ChromaDB
- Genre-specific context retrieval
- RAG integration in LangGraph workflows
"""

from script_doctor.state import ScriptState
from script_doctor.rag.vectorstore import get_style_guidelines


def dramaturg_node(state: ScriptState) -> dict:
    """Retrieve genre-specific style guidelines from the knowledge base.

    The Dramaturg queries ChromaDB to find relevant screenplay conventions
    and style rules for the selected genre, injecting them into the state
    for the Writer to use.

    Args:
        state: Current ScriptState with selected_genre

    Returns:
        Dictionary with style_guidelines and logged messages
    """
    genre = state['selected_genre']
    scene_prompt = state['scene_prompt']

    # Query the vector store for relevant style guidelines
    guidelines = get_style_guidelines(genre, scene_prompt)

    if guidelines:
        log_message = f"[DRAMATURG] Retrieved {len(guidelines)} characters of style guidelines for {genre}"
    else:
        guidelines = _get_fallback_guidelines(genre)
        log_message = f"[DRAMATURG] Using fallback guidelines for {genre}"

    return {
        "style_guidelines": guidelines,
        "messages": [log_message]
    }


def _get_fallback_guidelines(genre: str) -> str:
    """Provide basic genre guidelines if RAG retrieval fails.

    Args:
        genre: The selected genre

    Returns:
        Basic style guidelines string
    """
    fallbacks = {
        "noir": """FILM NOIR CONVENTIONS:
- Cynical, world-weary protagonists
- Femme fatale characters with hidden agendas
- High contrast lighting (implied in descriptions)
- Urban settings, rain, shadows, smoke
- Moral ambiguity and corruption themes
- Sparse, hardboiled dialogue
- First-person narration style (voiceover)
- Flashback structure common""",

        "comedy": """COMEDY CONVENTIONS:
- Timing is everything - use beats and pauses
- Rule of three for joke escalation
- Subverted expectations for punchlines
- Physical comedy described in action lines
- Snappy, witty dialogue exchanges
- Callback humor to earlier scenes
- Comedic misunderstandings
- Clear setup-payoff structure""",

        "drama": """DRAMA CONVENTIONS:
- Deep character development focus
- Emotional beats clearly marked
- Conflict escalation throughout
- Subtext in dialogue (what's NOT said)
- Cathartic moments for resolution
- Realistic, naturalistic dialogue
- Internal conflict externalized through action
- Theme reinforcement through imagery""",

        "thriller": """THRILLER CONVENTIONS:
- Tension building through pacing
- Strategic information reveals
- Red herrings and misdirection
- High stakes established early
- Ticking clock elements
- Claustrophobic or isolated settings
- Unreliable perspectives
- Plot twists that recontextualize earlier scenes"""
    }

    return fallbacks.get(genre.lower(), """GENERAL SCREENPLAY CONVENTIONS:
- Visual storytelling focus
- Present tense action lines
- Minimal dialogue direction
- Show, don't tell
- Scene economy - enter late, leave early""")
