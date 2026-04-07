# Script Doctor - LangGraph Training Engine

An educational "glass-box" application that teaches LangGraph internals through a screenplay revision workflow with full observability.

## Overview

Script Doctor demonstrates key LangGraph concepts:

- **Reducers**: The `messages` list uses `Annotated[list, operator.add]` to accumulate entries from each node
- **Vector RAG**: ChromaDB stores genre-specific style guidelines queried via OpenAI embeddings
- **Tools**: Analysis tools calculate word count, character count, and pace estimation
- **Conditional Edges**: Quality evaluation determines whether to continue revising or finish
- **Loops**: The workflow can loop up to 3 times based on director evaluation

## Architecture

```
START → Dramaturg → Writer → Supervisor → Director → [conditional]
                                                          ↓
                                                Writer (loop) OR END
```

### Nodes

| Node | Role | LLM |
|------|------|-----|
| **Dramaturg** | RAG retrieval of genre style guidelines | ChromaDB + text-embedding-3-small |
| **Writer** | Screenplay generation/revision | GPT-3.5-turbo |
| **Supervisor** | Tool execution (analysis metrics) | None (tool calls only) |
| **Director** | Quality evaluation and routing | GPT-4o |

## Setup

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) package manager
- OpenAI API key

### Installation

```bash
# Clone and navigate to directory
cd the-script-doctor

# Create .env file with your API key
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY

# Install dependencies
uv sync

# Seed the vector store with genre style guides
uv run python scripts/seed_vectorstore.py
```

## Usage

### Streamlit Frontend (Recommended)

The frontend provides full observability with state inspection, memory trace, and graph visualization:

```bash
uv run streamlit run frontend/app.py
```

Then open http://localhost:8501 in your browser.

### Command Line Interface

For a simple terminal-based experience:

```bash
uv run python main.py
```

### Running Tests

```bash
uv run pytest tests/ -v
```

## Project Structure

```
the-script-doctor/
├── src/
│   └── script_doctor/
│       ├── state.py            # ScriptState TypedDict with reducers
│       ├── graph.py            # LangGraph workflow assembly
│       ├── nodes/
│       │   ├── dramaturg.py    # RAG node (ChromaDB query)
│       │   ├── writer.py       # LLM node (GPT-3.5-turbo)
│       │   ├── supervisor.py   # Tools node (analysis)
│       │   └── director.py     # Conditional router (GPT-4o)
│       ├── tools/
│       │   └── analysis.py     # word_count, character_count, pace tools
│       └── rag/
│           ├── vectorstore.py  # ChromaDB setup
│           └── data/           # Genre style guide JSON files
├── frontend/
│   ├── app.py                  # Streamlit main app
│   ├── components.py           # UI components
│   ├── styles.py               # IBM Carbon CSS
│   └── config.py               # Frontend configuration
├── tests/
│   └── test_graph.py           # Unit tests
├── scripts/
│   └── seed_vectorstore.py     # ChromaDB seeding script
└── pyproject.toml
```

## LangGraph Concepts Demonstrated

### 1. State with Reducers

```python
class ScriptState(TypedDict):
    messages: Annotated[list[str], operator.add]  # Reducer!
    draft: str
    revision_count: int
    # ...
```

The `messages` field accumulates entries from each node using `operator.add`.

### 2. Conditional Edges

```python
workflow.add_conditional_edges(
    "director",
    should_continue,  # Returns "writer" or "end"
    {"writer": "writer", "end": END}
)
```

### 3. Tool Execution

```python
@tool
def pace_estimation_tool(word_count: int) -> dict:
    estimated_minutes = word_count / 130
    # ...
```

### 4. RAG Integration

```python
results = vectorstore.similarity_search(
    query,
    k=3,
    filter={"genre": genre.lower()}
)
```

## Supported Genres

- **Film Noir**: Cynical detectives, femme fatales, shadows and rain
- **Comedy**: Timing, callbacks, rule of three, subverted expectations
- **Drama**: Character development, emotional beats, conflict escalation
- **Thriller**: Tension building, reveals, red herrings, stakes escalation

## License

MIT
