"""Analysis tools for screenplay metrics.

This module demonstrates:
- LangChain @tool decorator usage
- Simple, focused tool functions
- Screenplay-specific metrics (word count → estimated runtime)
"""

from langchain_core.tools import tool


@tool
def character_count_tool(text: str) -> int:
    """Count the total number of characters in the screenplay text.

    Args:
        text: The screenplay draft text

    Returns:
        Total character count including whitespace
    """
    return len(text)


@tool
def word_count_tool(text: str) -> int:
    """Count the total number of words in the screenplay text.

    Args:
        text: The screenplay draft text

    Returns:
        Total word count
    """
    return len(text.split())


@tool
def pace_estimation_tool(word_count: int) -> dict:
    """Estimate the screenplay's runtime and pace metrics.

    Industry standard: ~130 words per minute of screen time.
    One screenplay page ≈ 1 minute of film.

    Args:
        word_count: Total words in the screenplay

    Returns:
        Dictionary with pace metrics:
        - estimated_minutes: Approximate runtime
        - estimated_pages: Approximate page count
        - pace_rating: slow/moderate/fast classification
    """
    # Industry standard: ~130 words per minute of screen time
    estimated_minutes = word_count / 130

    # Standard screenplay page: ~250 words
    estimated_pages = word_count / 250

    # Pace classification based on words per estimated minute
    if word_count < 100:
        pace_rating = "too_short"
    elif estimated_minutes < 1:
        pace_rating = "fast"
    elif estimated_minutes < 3:
        pace_rating = "moderate"
    else:
        pace_rating = "slow"

    return {
        "estimated_minutes": round(estimated_minutes, 2),
        "estimated_pages": round(estimated_pages, 2),
        "pace_rating": pace_rating,
        "word_count": word_count
    }


# List of all tools for easy import
analysis_tools = [character_count_tool, word_count_tool, pace_estimation_tool]
