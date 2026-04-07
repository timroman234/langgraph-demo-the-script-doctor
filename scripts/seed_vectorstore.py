#!/usr/bin/env python
"""Seed the ChromaDB vector store with genre style guides.

Usage:
    uv run python scripts/seed_vectorstore.py

This script populates the ChromaDB vector store with screenplay style
guidelines for all supported genres (noir, comedy, drama, thriller).
"""

import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

# Add src to path for imports
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from script_doctor.rag.vectorstore import seed_vectorstore, clear_vectorstore


def main():
    """Clear and reseed the vector store."""
    print("=" * 60)
    print("Script Doctor - ChromaDB Seeding Script")
    print("=" * 60)

    # Clear existing data
    print("\n[1/2] Clearing existing vector store...")
    clear_vectorstore()

    # Seed with fresh data
    print("\n[2/2] Seeding vector store with style guides...")
    data_dir = Path(__file__).parent.parent / "src" / "script_doctor" / "rag" / "data"
    count = seed_vectorstore(str(data_dir))

    print("\n" + "=" * 60)
    print(f"Seeding complete! Added {count} documents.")
    print("=" * 60)


if __name__ == "__main__":
    main()
