# The Script Doctor - Development Guide

## Project Overview

Educational glass-box application that teaches LangGraph internals through a screenplay revision workflow. Demonstrates the five LangGraph pillars: **Reducers**, **Vector RAG**, **Tools**, **Conditional Edges**, and **Loops**.

## Architecture

4-node LangGraph `StateGraph` with a conditional revision loop:

```
START -> dramaturg -> writer -> supervisor -> director -> [conditional]
                                                              |
                                                    writer (loop) OR END
```

- **Dramaturg** (`src/script_doctor/nodes/dramaturg.py`): Retrieves genre-specific style guidelines via ChromaDB RAG
- **Writer** (`src/script_doctor/nodes/writer.py`): Generates/revises screenplay scenes using GPT-3.5-turbo
- **Supervisor** (`src/script_doctor/nodes/supervisor.py`): Runs analysis tools (word count, character count, pace estimation)
- **Director** (`src/script_doctor/nodes/director.py`): Evaluates quality with GPT-4o, routes to writer (revise) or END (approve). Max 3 revisions.

### State

`ScriptState` TypedDict in `src/script_doctor/state.py`. The `messages` field uses `Annotated[list, operator.add]` reducer for accumulation across nodes.

### Conditional Routing

`should_continue()` in `director.py` checks for "APPROVED", "FINAL", or max revision count to decide between `"writer"` and `"end"`.

## Key Files

| File | Purpose |
|------|---------|
| `src/script_doctor/state.py` | ScriptState TypedDict with reducer |
| `src/script_doctor/graph.py` | StateGraph assembly, edges, compilation |
| `src/script_doctor/nodes/*.py` | 4 graph nodes |
| `src/script_doctor/tools/analysis.py` | 3 analysis tools |
| `src/script_doctor/rag/vectorstore.py` | ChromaDB setup, seed, query |
| `src/script_doctor/rag/data/*.json` | Genre style guides (noir, comedy, drama, thriller) |
| `main.py` | CLI entry point |
| `frontend/app.py` | Streamlit UI with full observability |
| `frontend/styles.py` | IBM Carbon Design CSS |
| `scripts/seed_vectorstore.py` | ChromaDB seeding script |
| `tests/test_graph.py` | Tests for state, tools, routing, loops, reducers |

## Setup

```bash
# Install dependencies
uv sync

# Set up environment
cp .env.example .env
# Add your OPENAI_API_KEY to .env

# Seed the vector store (required before first run)
uv run python scripts/seed_vectorstore.py

# Run CLI
uv run python main.py

# Run Streamlit frontend
uv run streamlit run frontend/app.py
```

## Environment

- Requires `OPENAI_API_KEY` in `.env`
- Python >= 3.12
- ChromaDB stores data in `chroma_db/` at project root (absolute path, CWD-independent)

## Development

```bash
# Run tests
uv run pytest tests/ -v

# Run a specific test
uv run pytest tests/test_graph.py::test_name -v
```

### Code Patterns

- All nodes accept `ScriptState` and return a partial dict to merge back into state
- The `messages` list is append-only via the reducer; never replace it, always return `{"messages": [new_entry]}`
- Tools are plain functions decorated for LangChain; they live in `src/script_doctor/tools/`
- RAG data lives in `src/script_doctor/rag/data/` as JSON files with `genre` and `sections` keys
