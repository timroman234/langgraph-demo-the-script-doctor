"""ChromaDB vector store setup for genre style guides.

This module demonstrates:
- Persistent ChromaDB storage setup
- OpenAI embeddings integration
- Metadata filtering for genre-specific retrieval
"""

import os
from pathlib import Path
import json

import chromadb
from chromadb.config import Settings
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma


# Persistent storage path (absolute, relative to project root)
CHROMA_DB_PATH = str(Path(__file__).resolve().parents[3] / "chroma_db")
COLLECTION_NAME = "genre_style_guides"


def get_vectorstore() -> Chroma:
    """Get or create the ChromaDB vector store with OpenAI embeddings.

    Returns:
        Chroma vector store instance with persistent storage
    """
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DB_PATH,
    )

    return vectorstore


def get_style_guidelines(genre: str, query: str, k: int = 3) -> str:
    """Retrieve genre-specific style guidelines from the vector store.

    Args:
        genre: Genre to filter by (noir, comedy, drama, thriller)
        query: Scene description or context for semantic search
        k: Number of documents to retrieve

    Returns:
        Concatenated style guidelines text
    """
    try:
        vectorstore = get_vectorstore()

        # Query with genre filter
        results = vectorstore.similarity_search(
            query,
            k=k,
            filter={"genre": genre.lower()}
        )

        if results:
            guidelines = "\n\n".join([doc.page_content for doc in results])
            return guidelines

    except Exception as e:
        print(f"[RAG] Error retrieving guidelines: {e}")

    return ""


def seed_vectorstore(data_dir: str | None = None) -> int:
    """Seed the vector store with genre style guide documents.

    Args:
        data_dir: Optional path to JSON style guide files.
                  Defaults to src/script_doctor/rag/data/

    Returns:
        Number of documents added
    """
    if data_dir is None:
        data_dir = Path(__file__).parent / "data"
    else:
        data_dir = Path(data_dir)

    vectorstore = get_vectorstore()
    documents_added = 0

    # Load all JSON files from data directory
    for json_file in data_dir.glob("*.json"):
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                style_data = json.load(f)

            genre = style_data.get("genre", "unknown")
            sections = style_data.get("sections", [])

            for section in sections:
                title = section.get("title", "")
                content = section.get("content", "")
                full_text = f"{title}\n\n{content}"

                # Add to vector store with metadata
                vectorstore.add_texts(
                    texts=[full_text],
                    metadatas=[{
                        "genre": genre.lower(),
                        "section": title,
                        "source": json_file.name
                    }]
                )
                documents_added += 1

            print(f"[RAG] Loaded {len(sections)} sections from {json_file.name}")

        except Exception as e:
            print(f"[RAG] Error loading {json_file}: {e}")

    print(f"[RAG] Total documents added: {documents_added}")
    return documents_added


def clear_vectorstore() -> None:
    """Clear all documents from the vector store.

    Useful for testing or reseeding.
    """
    try:
        client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        client.delete_collection(COLLECTION_NAME)
        print(f"[RAG] Cleared collection: {COLLECTION_NAME}")
    except Exception as e:
        print(f"[RAG] Error clearing collection: {e}")
