# The Script Doctor -- LangGraph Learning Guide

A step-by-step tutorial that teaches LangGraph internals using a real screenplay revision workflow. By the end of this guide you will understand how state, nodes, edges, tools, RAG, and loops combine to form a working agentic application.

---

## Table of Contents

1. [What You'll Build](#chapter-1--what-youll-build)
2. [State: The Heart of Every Graph](#chapter-2--state-the-heart-of-every-graph)
3. [Defining the Graph](#chapter-3--defining-the-graph)
4. [Node 1: Dramaturg (Vector RAG)](#chapter-4--node-1-dramaturg-vector-rag)
5. [Node 2: Writer (LLM Generation)](#chapter-5--node-2-writer-llm-generation)
6. [Node 3: Supervisor (Tool Execution)](#chapter-6--node-3-supervisor-tool-execution)
7. [Node 4: Director (Evaluation + Conditional Routing)](#chapter-7--node-4-director-evaluation--conditional-routing)
8. [The Revision Loop](#chapter-8--the-revision-loop)
9. [Running the App & Observing the Graph](#chapter-9--running-the-app--observing-the-graph)

---

## Chapter 1 -- What You'll Build

The Script Doctor is a four-node LangGraph application that generates and iteratively revises screenplay scenes. A user provides a scene prompt and a genre; the graph retrieves style guidelines, writes a draft, analyzes it with tools, and evaluates it with a separate LLM -- looping back for revisions until the draft is good enough or the maximum number of revisions is reached.

### The Five LangGraph Pillars

This project is designed to teach five core LangGraph concepts through working code:

| Pillar | Where It Appears |
|---|---|
| **Reducers** | The `messages` field accumulates entries from every node |
| **Vector RAG** | The Dramaturg node queries ChromaDB for genre style guides |
| **Tools** | The Supervisor node runs word count, character count, and pace estimation tools |
| **Conditional Edges** | The Director node routes to either the Writer (revise) or END (approve) |
| **Loops** | The Writer-Supervisor-Director cycle repeats up to 3 times |

### Architecture Diagram

```
START --> Dramaturg --> Writer --> Supervisor --> Director --+
                         ^                                  |
                         |          (quality < 8 AND        |
                         +-------  revisions < 3)           |
                                                            |
                                    (quality >= 8 OR        |
                          END <---  revisions >= 3) --------+
```

### Mermaid Diagram

You can render this in any Mermaid-compatible viewer:

```mermaid
graph TD
    START((Start)) --> DRAMATURG[Dramaturg<br/>RAG Retrieval]
    DRAMATURG --> WRITER[Writer<br/>GPT-3.5-turbo]
    WRITER --> SUPERVISOR[Supervisor<br/>Tool Analysis]
    SUPERVISOR --> DIRECTOR[Director<br/>GPT-4o Evaluation]
    DIRECTOR -->|quality >= 8 OR<br/>revisions >= 3| END((End))
    DIRECTOR -->|needs revision| WRITER

    style DRAMATURG fill:#4589ff,stroke:#0043ce,color:#fff
    style WRITER fill:#24a148,stroke:#198038,color:#fff
    style SUPERVISOR fill:#f1c21b,stroke:#d2a106,color:#000
    style DIRECTOR fill:#da1e28,stroke:#a2191f,color:#fff
    style START fill:#6929c4,stroke:#491d8b,color:#fff
    style END fill:#6929c4,stroke:#491d8b,color:#fff
```

---

## Chapter 2 -- State: The Heart of Every Graph

**File:** `src/script_doctor/state.py`

Every LangGraph application revolves around a **state object** that flows through the graph. Nodes read from state, do work, and return partial updates that get merged back in. The state schema defines the shape of the data every node can see.

### The State Schema

LangGraph uses Python's `TypedDict` to declare state schemas. This gives you type safety and clear documentation of every field:

```python
from typing import Annotated, TypedDict
import operator


class ScriptState(TypedDict):
    messages: Annotated[list[str], operator.add]  # Reducer: accumulates across node calls
    draft: str
    style_guidelines: str
    analysis_report: dict
    revision_count: int
    scene_prompt: str
    selected_genre: str
    director_decision: str
```

Each field serves a specific role:

| Field | Type | Purpose |
|---|---|---|
| `messages` | `list[str]` | Log of all node outputs (uses a **reducer** -- see below) |
| `draft` | `str` | The current screenplay draft text |
| `style_guidelines` | `str` | Genre-specific rules retrieved from RAG |
| `analysis_report` | `dict` | Metrics from tool execution (word count, pace, etc.) |
| `revision_count` | `int` | Number of revision iterations completed |
| `scene_prompt` | `str` | The user's original scene description |
| `selected_genre` | `str` | Genre chosen by the user |
| `director_decision` | `str` | Routing decision from the Director node |

### Reducer Deep-Dive

Most fields use **last-write-wins**: when a node returns `{"draft": "new text"}`, the old draft is replaced entirely. But `messages` behaves differently:

```python
messages: Annotated[list[str], operator.add]
```

The `Annotated[..., operator.add]` syntax tells LangGraph: "When a node returns new messages, **append** them to the existing list instead of replacing it." This is a **reducer** -- a function that combines old and new values.

Here is what happens step by step:

1. Initial state: `messages = ["[SYSTEM] Starting..."]`
2. Dramaturg returns: `{"messages": ["[DRAMATURG] Retrieved guidelines"]}`
3. Reducer runs: `["[SYSTEM] Starting..."] + ["[DRAMATURG] Retrieved guidelines"]`
4. State now has: `messages = ["[SYSTEM] Starting...", "[DRAMATURG] Retrieved guidelines"]`
5. Writer returns: `{"messages": ["[WRITER] Revision 1: Generated 350 words"]}`
6. Reducer runs again: previous list + new list
7. State now has 3 messages, and so on...

> **Key Concept:** Without the reducer annotation, each node would *replace* the messages list. The reducer makes `messages` an append-only log that grows with every node execution -- providing a built-in audit trail of the entire workflow.

### The Factory Function

`create_initial_state()` builds a clean starting state:

```python
def create_initial_state(scene_prompt: str, genre: str) -> ScriptState:
    return ScriptState(
        messages=[f"[SYSTEM] Starting screenplay revision for genre: {genre}"],
        draft="",
        style_guidelines="",
        analysis_report={},
        revision_count=0,
        scene_prompt=scene_prompt,
        selected_genre=genre,
        director_decision=""
    )
```

Notice that `messages` starts with one entry. Every node will add to this list via the reducer. By the time the graph finishes, `messages` contains a complete trace of every step.

---

## Chapter 3 -- Defining the Graph

**File:** `src/script_doctor/graph.py`

This file wires everything together: it creates the graph, registers nodes, defines edges, and compiles.

### Step 1: Bind State to Graph

```python
from langgraph.graph import StateGraph, START, END
from script_doctor.state import ScriptState

workflow = StateGraph(ScriptState)
```

`StateGraph(ScriptState)` creates a new graph that uses `ScriptState` as its data schema. Every node registered on this graph will receive a `ScriptState` and must return a partial dict compatible with it.

### Step 2: Register Nodes

```python
workflow.add_node("dramaturg", dramaturg_node)
workflow.add_node("writer", writer_node)
workflow.add_node("supervisor", supervisor_node)
workflow.add_node("director", director_node)
```

Each `add_node()` call associates a string name with a Python function. The name is used when defining edges. The function must accept `ScriptState` and return a `dict` containing the state keys it wants to update.

### Step 3: Define Linear Edges

```python
workflow.add_edge(START, "dramaturg")    # Entry point
workflow.add_edge("dramaturg", "writer") # After RAG retrieval, generate draft
workflow.add_edge("writer", "supervisor")# After writing, analyze the draft
workflow.add_edge("supervisor", "director")# After analysis, evaluate quality
```

`add_edge(A, B)` creates a deterministic (unconditional) edge: after node A finishes, node B always runs next. `START` is a special sentinel marking the graph entry point.

### Step 4: Define Conditional Edges

```python
workflow.add_conditional_edges(
    "director",
    should_continue,
    {
        "writer": "writer",  # Continue revising
        "end": END           # Finish workflow
    }
)
```

This is where the loop happens. After the Director node runs, LangGraph calls `should_continue(state)` to decide which node to go to next. The function returns a string (`"writer"` or `"end"`), and the mapping dict translates that string to the actual node (or `END`).

> **Key Concept:** LangGraph does not have an explicit "loop" construct. Loops emerge naturally from conditional edges that route back to an earlier node. The `should_continue` function is the only thing that decides whether the loop continues or terminates.

### Step 5: Compile

```python
graph = workflow.compile()
```

`compile()` validates the graph (checks for disconnected nodes, invalid edges, etc.) and returns an executable object. You cannot add nodes or edges after compilation.

### Streaming vs. Batch Execution

The compiled graph supports two execution modes:

```python
# Streaming: yields intermediate state after each node
for state in graph.stream(initial_state, stream_mode="values"):
    print(state["messages"][-1])  # Print latest message

# Batch: runs the entire graph and returns only the final state
final_state = graph.invoke(initial_state)
```

Use `stream()` when you want to show progress in a UI. Use `invoke()` when you only care about the final result. The `stream_mode="values"` argument tells LangGraph to yield the full state after each node, not just the delta.

---

## Chapter 4 -- Node 1: Dramaturg (Vector RAG)

**Files:**
- `src/script_doctor/nodes/dramaturg.py`
- `src/script_doctor/rag/vectorstore.py`
- `src/script_doctor/rag/data/*.json`

The Dramaturg is the first node to execute. It queries a ChromaDB vector store for genre-specific screenplay style guidelines, giving the Writer node context about how to write in the chosen genre.

### The Node Contract

Every LangGraph node follows the same contract: accept `ScriptState`, return a partial `dict`:

```python
def dramaturg_node(state: ScriptState) -> dict:
    genre = state['selected_genre']
    scene_prompt = state['scene_prompt']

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
```

The returned dict only includes the keys this node updates. LangGraph merges these into the full state -- `style_guidelines` is replaced (last-write-wins), and `messages` is appended (reducer).

### ChromaDB Setup

The vector store uses OpenAI's `text-embedding-3-small` model to create embeddings:

```python
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

CHROMA_DB_PATH = str(Path(__file__).resolve().parents[3] / "chroma_db")
COLLECTION_NAME = "genre_style_guides"

def get_vectorstore() -> Chroma:
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DB_PATH,
    )
    return vectorstore
```

`persist_directory` means the vector store is saved to disk. Once seeded, it persists across restarts.

### Similarity Search with Metadata Filtering

The retrieval function combines semantic similarity with metadata filtering:

```python
def get_style_guidelines(genre: str, query: str, k: int = 3) -> str:
    vectorstore = get_vectorstore()
    results = vectorstore.similarity_search(
        query,
        k=k,
        filter={"genre": genre.lower()}
    )
    if results:
        guidelines = "\n\n".join([doc.page_content for doc in results])
        return guidelines
    return ""
```

The `filter={"genre": genre.lower()}` argument ensures only documents tagged with the selected genre are considered. The `query` parameter (the user's scene prompt) drives the semantic ranking within that genre.

### JSON Data Format

Style guides are stored as JSON files in `src/script_doctor/rag/data/`. Each genre has its own file (e.g., `noir.json`):

```json
{
  "genre": "noir",
  "title": "Film Noir Screenplay Style Guide",
  "sections": [
    {
      "title": "FILM NOIR - Visual Language",
      "content": "Film noir is defined by its visual poetry of shadows and light..."
    },
    {
      "title": "FILM NOIR - Character Archetypes",
      "content": "Noir characters exist in moral gray zones..."
    }
  ]
}
```

Each section becomes a separate document in ChromaDB. The `genre` field is stored as metadata for filtering.

### Seeding the Vector Store

The `seed_vectorstore()` function reads all JSON files, splits them into sections, and adds each section as a separate document with metadata:

```python
for section in sections:
    title = section.get("title", "")
    content = section.get("content", "")
    full_text = f"{title}\n\n{content}"

    vectorstore.add_texts(
        texts=[full_text],
        metadatas=[{
            "genre": genre.lower(),
            "section": title,
            "source": json_file.name
        }]
    )
```

You must run the seeding script before the first run: `uv run python scripts/seed_vectorstore.py`

### Fallback Pattern

If RAG retrieval fails (empty database, network error, etc.), the Dramaturg falls back to hardcoded guidelines:

```python
if guidelines:
    log_message = f"[DRAMATURG] Retrieved {len(guidelines)} characters of style guidelines for {genre}"
else:
    guidelines = _get_fallback_guidelines(genre)
    log_message = f"[DRAMATURG] Using fallback guidelines for {genre}"
```

> **Key Concept:** Always design RAG nodes with a fallback. External dependencies (vector databases, embedding APIs) can fail. The graph should degrade gracefully rather than crash.

---

## Chapter 5 -- Node 2: Writer (LLM Generation)

**File:** `src/script_doctor/nodes/writer.py`

The Writer node is the creative engine. It calls GPT-3.5-turbo to generate or revise screenplay scenes based on the current state.

### LLM Instantiation

```python
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
```

`temperature=0.7` balances creativity with coherence -- appropriate for creative writing. A lower temperature would produce more predictable output.

### SystemMessage + HumanMessage Pattern

LangChain's chat models expect a list of message objects:

```python
messages = [
    SystemMessage(content=system_prompt),
    HumanMessage(content=user_prompt)
]

response = llm.invoke(messages)
new_draft = response.content
```

The `SystemMessage` sets the LLM's role and context (genre, style guidelines, formatting rules). The `HumanMessage` contains the specific request. This is the standard pattern for all LangChain chat model calls.

### Conditional Prompting: Initial vs. Revision

The Writer behaves differently on the first pass versus subsequent revisions:

```python
if state['revision_count'] == 0:
    user_prompt = f"""Write a screenplay scene based on this prompt:

{state['scene_prompt']}

Create a complete, engaging scene that showcases the {state['selected_genre']} genre."""
else:
    feedback = state.get('director_decision', 'Please improve the scene.')
    user_prompt = f"""CURRENT DRAFT:
{state['draft']}

DIRECTOR'S FEEDBACK:
{feedback}

Please revise the screenplay scene, addressing the feedback while maintaining
the {state['selected_genre']} genre conventions. This is revision #{state['revision_count'] + 1}."""
```

When `revision_count == 0`, the Writer generates a fresh scene from the user's prompt. On subsequent passes, it receives the existing draft along with the Director's feedback and is asked to revise.

### Revision Count Increment

The Writer is the only node that increments `revision_count`:

```python
revision_num = state['revision_count'] + 1

return {
    "draft": new_draft,
    "revision_count": revision_num,
    "messages": [log_message]
}
```

> **Key Concept:** Only one node should own a counter field. If multiple nodes incremented `revision_count`, it would be difficult to reason about the loop's termination condition. The Writer increments it; the Director reads it for routing decisions.

---

## Chapter 6 -- Node 3: Supervisor (Tool Execution)

**Files:**
- `src/script_doctor/nodes/supervisor.py`
- `src/script_doctor/tools/analysis.py`

The Supervisor node runs analysis tools on the current draft, building a metrics report for the Director to use during evaluation.

### The `@tool` Decorator

LangChain provides a `@tool` decorator that turns a plain function into a tool with metadata:

```python
from langchain_core.tools import tool

@tool
def word_count_tool(text: str) -> int:
    """Count the total number of words in the screenplay text.

    Args:
        text: The screenplay draft text

    Returns:
        Total word count
    """
    return len(text.split())
```

The decorator reads the function's docstring and type hints to create a tool description. This description is what LLMs see when deciding which tool to call (though in this project, tools are called programmatically rather than by an LLM).

### The Three Analysis Tools

| Tool | Input | Output |
|---|---|---|
| `character_count_tool` | `text: str` | `int` -- total character count |
| `word_count_tool` | `text: str` | `int` -- total word count |
| `pace_estimation_tool` | `word_count: int` | `dict` with `estimated_minutes`, `estimated_pages`, `pace_rating` |

The pace estimation tool uses the industry standard of ~130 words per minute of screen time:

```python
@tool
def pace_estimation_tool(word_count: int) -> dict:
    """Estimate the screenplay's runtime and pace metrics."""
    estimated_minutes = word_count / 130
    estimated_pages = word_count / 250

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
```

### Tool Invocation Pattern

Tools are invoked with a dictionary, not raw values:

```python
char_count = character_count_tool.invoke({"text": draft})
word_count = word_count_tool.invoke({"text": draft})
pace_metrics = pace_estimation_tool.invoke({"word_count": word_count})
```

> **Key Concept:** LangChain tools always expect a dict keyed by parameter name, matching the function signature. Even if the tool has only one parameter, you must wrap it: `tool.invoke({"text": value})`, not `tool.invoke(value)`. This consistency makes tools interchangeable regardless of their signature.

### Building the Analysis Report

The Supervisor combines all tool outputs into a structured report:

```python
analysis_report = {
    "character_count": char_count,
    "word_count": word_count,
    "pace": pace_metrics,
    "revision_number": state['revision_count'],
    "genre": state['selected_genre']
}
```

### Error Handling for Empty Drafts

If no draft exists (shouldn't happen in normal flow, but defensive coding matters), the Supervisor returns an error report instead of crashing:

```python
if not draft:
    return {
        "analysis_report": {
            "error": "No draft to analyze",
            "word_count": 0,
            "character_count": 0,
            "pace": {}
        },
        "messages": ["[SUPERVISOR] No draft available for analysis"]
    }
```

---

## Chapter 7 -- Node 4: Director (Evaluation + Conditional Routing)

**File:** `src/script_doctor/nodes/director.py`

The Director is the most complex node. It evaluates the draft using GPT-4o, extracts a quality score, and produces a decision string that drives the conditional routing logic.

### Using a Higher-Capability Model

```python
llm = ChatOpenAI(model="gpt-4o", temperature=0)
```

The Director uses GPT-4o (more capable than the Writer's GPT-3.5-turbo) because evaluation requires nuanced judgment. `temperature=0` makes the evaluation deterministic -- the same draft should receive the same score.

### Structured Output Parsing

The Director prompts the LLM to respond in a specific format:

```
QUALITY_SCORE: [1-10]
FEEDBACK: [Specific feedback for improvement]
READY: [YES/NO]
```

The `_extract_quality_score()` function parses this:

```python
def _extract_quality_score(evaluation: str) -> int:
    try:
        for line in evaluation.split('\n'):
            if 'QUALITY_SCORE' in line.upper():
                parts = line.split(':')
                if len(parts) >= 2:
                    score_str = parts[1].strip().split()[0]
                    score = int(score_str)
                    return max(1, min(10, score))  # Clamp to 1-10
    except (ValueError, IndexError):
        pass
    return 5  # Default score if parsing fails
```

Two safety mechanisms:
- **Clamping:** `max(1, min(10, score))` ensures the score stays in the valid 1-10 range even if the LLM returns something unexpected.
- **Default fallback:** If parsing fails entirely, a score of 5 is returned -- neither approving nor strongly rejecting.

### Constants That Control the Loop

```python
MAX_REVISIONS = 3
QUALITY_THRESHOLD = 8
```

These two constants define the loop's behavior:
- `QUALITY_THRESHOLD = 8`: Drafts scoring 8 or above are approved.
- `MAX_REVISIONS = 3`: The loop runs at most 3 times, regardless of quality.

### Decision Strings

The Director encodes its routing intent using specific prefixes:

```python
if should_end:
    if quality_score >= QUALITY_THRESHOLD:
        decision = f"APPROVED (Score: {quality_score}/10) - Scene meets quality standards."
    else:
        decision = f"FINAL (Score: {quality_score}/10) - Maximum revisions reached."
else:
    decision = f"REVISE (Score: {quality_score}/10) - {evaluation}"
```

- **"APPROVED"**: The draft met the quality threshold.
- **"FINAL"**: The maximum revision count was reached; accept whatever quality we have.
- **"REVISE"**: The draft needs more work, and we have revisions remaining.

### The `should_continue()` Router Function

This is the function that LangGraph calls after the Director node to decide the next step:

```python
def should_continue(state: ScriptState) -> str:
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
```

It returns one of two strings:
- `"writer"` -- routes back to the Writer node (loop continues)
- `"end"` -- routes to `END` (graph finishes)

These strings match the keys in the `add_conditional_edges()` mapping from Chapter 3:

```python
workflow.add_conditional_edges(
    "director",
    should_continue,
    {
        "writer": "writer",  # "writer" -> writer node
        "end": END           # "end" -> END sentinel
    }
)
```

> **Key Concept:** The router function is a pure function of state. It does not have side effects or make API calls. It simply inspects the current state and returns a string. LangGraph handles the actual routing based on the edge mapping.

Three conditions cause the loop to exit:
1. The decision contains "APPROVED" (quality-driven exit)
2. The revision count reached `MAX_REVISIONS` (count-driven exit)
3. The decision contains "FINAL" (explicit termination)

---

## Chapter 8 -- The Revision Loop

LangGraph does not have a `for` loop or `while` loop construct. The revision loop emerges entirely from the graph structure: the conditional edge from Director can route back to Writer, which then flows through Supervisor and Director again.

### Execution Trace: A Complete Run

Here is what happens during a typical run with 2 revisions:

**Pass 1 (Initial Generation):**

| Step | Node | Key Action | State Changes |
|---|---|---|---|
| 1 | Dramaturg | Queries ChromaDB for noir style guides | `style_guidelines` = retrieved text |
| 2 | Writer | Generates initial draft (`revision_count == 0`) | `draft` = new scene, `revision_count` = 1 |
| 3 | Supervisor | Runs word count, character count, pace tools | `analysis_report` = metrics dict |
| 4 | Director | Evaluates quality: score 5/10 | `director_decision` = "REVISE (Score: 5/10)..." |

`should_continue()` returns `"writer"` -- loop back.

**Pass 2 (First Revision):**

| Step | Node | Key Action | State Changes |
|---|---|---|---|
| 5 | Writer | Revises draft using Director's feedback | `draft` = revised scene, `revision_count` = 2 |
| 6 | Supervisor | Re-analyzes the revised draft | `analysis_report` = updated metrics |
| 7 | Director | Evaluates quality: score 7/10 | `director_decision` = "REVISE (Score: 7/10)..." |

`should_continue()` returns `"writer"` -- loop back again.

**Pass 3 (Second Revision):**

| Step | Node | Key Action | State Changes |
|---|---|---|---|
| 8 | Writer | Revises draft again | `draft` = final scene, `revision_count` = 3 |
| 9 | Supervisor | Analyzes final draft | `analysis_report` = final metrics |
| 10 | Director | Evaluates quality: score 7/10, but revisions = 3 | `director_decision` = "FINAL (Score: 7/10)..." |

`should_continue()` returns `"end"` because `revision_count >= MAX_REVISIONS`. Graph finishes.

### Why Doesn't Dramaturg Run Again?

Notice that when the Director routes back to Writer, the flow goes `Writer -> Supervisor -> Director`, not `Dramaturg -> Writer -> Supervisor -> Director`. The Dramaturg is skipped because the conditional edge points to `"writer"`, not `"dramaturg"`. The style guidelines were retrieved once and remain in state.

### The Role of `revision_count`

`revision_count` is the loop counter, but it is managed by application logic, not by LangGraph itself:
- The Writer increments it each time it runs.
- The Director reads it to decide termination.
- LangGraph does not know or care about `revision_count` -- it just calls `should_continue()` and follows the returned string.

### Two Termination Paths

1. **Quality-driven:** The Director gives a score >= 8. The decision string contains "APPROVED". `should_continue()` returns `"end"` regardless of revision count. This can happen after just 1 revision.

2. **Count-driven:** `revision_count` reaches 3 (meaning the Writer has run 3 times). The Director marks it as "FINAL". `should_continue()` returns `"end"` even if the quality score is low.

### Reducer Accumulation Across Loop Iterations

The `messages` list provides visible proof of looping. After a run with 2 revisions, it might look like:

```
[0] [SYSTEM] Starting screenplay revision for genre: noir
[1] [DRAMATURG] Retrieved 1247 characters of style guidelines for noir
[2] [WRITER] Revision 1: Generated 350 words
[3] [SUPERVISOR] Analysis Complete - Words: 350, Est. Runtime: 2.69 min, Pace: moderate
[4] [DIRECTOR] Evaluation - Score: 5/10, Revision: 1/3, Decision: WRITER
[5] [WRITER] Revision 2: Generated 420 words
[6] [SUPERVISOR] Analysis Complete - Words: 420, Est. Runtime: 3.23 min, Pace: slow
[7] [DIRECTOR] Evaluation - Score: 7/10, Revision: 2/3, Decision: WRITER
[8] [WRITER] Revision 3: Generated 380 words
[9] [SUPERVISOR] Analysis Complete - Words: 380, Est. Runtime: 2.92 min, Pace: moderate
[10] [DIRECTOR] Evaluation - Score: 7/10, Revision: 3/3, Decision: END
```

Each node appends exactly one message. The pattern repeats for each loop iteration. This is the reducer in action -- `operator.add` concatenates each node's `["message"]` list onto the growing `messages` list in state.

---

## Chapter 9 -- Running the App & Observing the Graph

### Setup

```bash
# 1. Install dependencies
uv sync

# 2. Set up environment
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY

# 3. Seed the vector store (required before first run)
uv run python scripts/seed_vectorstore.py
```

The seeding script loads all JSON files from `src/script_doctor/rag/data/` into ChromaDB. You only need to run it once (the data persists in the `chroma_db/` directory).

### CLI Mode

```bash
uv run python main.py
```

The CLI walks you through:
1. Selecting a genre (noir, comedy, drama, thriller)
2. Entering a scene description
3. Watching the graph execute with live status messages
4. Viewing the final draft and analysis report

Each `[NODE_NAME]` prefixed message corresponds to a node completing its work.

### Streamlit Frontend

```bash
uv run streamlit run frontend/app.py
```

The Streamlit frontend provides four observability panels that make LangGraph concepts visible:

**Mermaid Graph (Sidebar):** A visual diagram of the workflow with the currently active node highlighted. Watch it update as the graph streams through each node.

**State Inspector:** Shows live `ScriptState` values -- revision count, selected genre, director decision, analysis report. This panel lets you see how state changes after each node.

**Memory Trace:** Displays the `messages` list growing in real time. This is the reducer in action -- you can watch new entries append with each node execution. During a loop, you will see the Writer/Supervisor/Director pattern repeat.

**RAG Context:** Shows the style guidelines retrieved from ChromaDB. This panel demonstrates the RAG pillar -- the content here came from vector similarity search, not from the LLM.

### Running Tests

```bash
# Run all tests
uv run pytest tests/ -v

# Run a specific test
uv run pytest tests/test_graph.py::TestDirectorRouting -v
```

The test suite in `tests/test_graph.py` covers five areas:

| Test Class | What It Tests |
|---|---|
| `TestState` | Initial state creation, reducer annotation behavior |
| `TestAnalysisTools` | Character count, word count, pace estimation tools |
| `TestDirectorRouting` | `should_continue()` with APPROVED, max revisions, and REVISE decisions |
| `TestLoopBehavior` | Revision count limits, early exit on high quality |
| `TestReducerBehavior` | Message accumulation across simulated node calls |

> **Key Concept:** The tests verify each LangGraph pillar in isolation. `TestState` covers reducers. `TestAnalysisTools` covers tools. `TestDirectorRouting` covers conditional edges. `TestLoopBehavior` covers loops. The RAG pillar is tested implicitly through the Dramaturg node's fallback behavior.

---

## Summary

You have now seen how five LangGraph concepts come together in a working application:

1. **Reducers** (`Annotated[list[str], operator.add]`) give you append-only state fields that accumulate across node executions.
2. **Vector RAG** (ChromaDB + OpenAI embeddings) injects external knowledge into the workflow via similarity search with metadata filtering.
3. **Tools** (`@tool` decorator + `.invoke()`) let nodes call structured functions and build reports from the results.
4. **Conditional Edges** (`add_conditional_edges` + router function) enable dynamic routing based on state values.
5. **Loops** emerge naturally from conditional edges that route back to earlier nodes, controlled by counters and quality thresholds in state.

The graph has no hidden magic. Every decision is visible in the state, every message is accumulated by the reducer, and every routing choice is made by a simple Python function that inspects the current state and returns a string.
