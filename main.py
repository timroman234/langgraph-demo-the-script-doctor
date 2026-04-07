#!/usr/bin/env python
"""Script Doctor - LangGraph Training Engine CLI.

Simple command-line interface for running the screenplay revision workflow.

Usage:
    uv run python main.py
"""

import sys
from pathlib import Path

# Add src to path for imports
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

from dotenv import load_dotenv
load_dotenv()

from script_doctor.state import create_initial_state
from script_doctor.graph import create_graph


def main():
    """Run the screenplay revision workflow interactively."""
    print("=" * 60)
    print("Script Doctor - LangGraph Training Engine")
    print("=" * 60)
    print()

    # Genre selection
    genres = ["noir", "comedy", "drama", "thriller"]
    print("Available genres:")
    for i, genre in enumerate(genres, 1):
        print(f"  {i}. {genre.capitalize()}")

    while True:
        try:
            choice = input("\nSelect genre (1-4): ").strip()
            genre_idx = int(choice) - 1
            if 0 <= genre_idx < len(genres):
                selected_genre = genres[genre_idx]
                break
            print("Please enter a number between 1 and 4.")
        except ValueError:
            print("Please enter a valid number.")

    print(f"\nSelected genre: {selected_genre.upper()}")

    # Scene prompt
    print("\nDescribe your scene (press Enter twice to finish):")
    lines = []
    while True:
        line = input()
        if line:
            lines.append(line)
        else:
            if lines:
                break
            print("Please enter a scene description.")

    scene_prompt = "\n".join(lines)
    print()

    # Create and run the graph
    print("=" * 60)
    print("Starting screenplay revision workflow...")
    print("=" * 60)
    print()

    graph = create_graph()
    initial_state = create_initial_state(scene_prompt, selected_genre)

    # Stream the workflow
    for state in graph.stream(initial_state, stream_mode="values"):
        messages = state.get("messages", [])
        if messages:
            # Print the latest message
            print(messages[-1])

    # Print final draft
    print()
    print("=" * 60)
    print("FINAL SCREENPLAY DRAFT")
    print("=" * 60)
    print()
    print(state.get("draft", "No draft generated."))
    print()

    # Print final stats
    analysis = state.get("analysis_report", {})
    if analysis:
        print("=" * 60)
        print("ANALYSIS REPORT")
        print("=" * 60)
        print(f"  Word Count: {analysis.get('word_count', 'N/A')}")
        pace = analysis.get("pace", {})
        if pace:
            print(f"  Estimated Runtime: {pace.get('estimated_minutes', 'N/A')} minutes")
            print(f"  Pace Rating: {pace.get('pace_rating', 'N/A')}")
        print(f"  Revisions: {state.get('revision_count', 0)}")
    print()


if __name__ == "__main__":
    main()
