# PRD: Project "Script Doctor" – LangGraph Training Engine

This document outlines the requirements for **Script Doctor**, an interactive educational platform designed to teach the internal mechanics of **LangGraph** through a simulated screenplay revision workflow.

---

## 1. Project Vision

**Script Doctor** is a "glass-box" application. Unlike standard RAG demos, it prioritizes **observability**. It allows students to see how an AI agent uses tools, queries a vector database, and enters iterative loops to polish a creative script.

---

## 2. Core Educational Objectives

The application is architected to demonstrate five specific LangGraph pillars:

| Pillar                | Educational Goal                                                                                  |
| :-------------------- | :------------------------------------------------------------------------------------------------ |
| **The Reducer**       | Show how `Annotated[list, operator.add]` accumulates a "Critique Log" over multiple loops.        |
| **Vector RAG**        | Demonstrate context injection by fetching "Genre Style Guides" from a vector store.               |
| **Tools**             | Integrate deterministic Python functions (e.g., word count, character validation) into the graph. |
| **Conditional Edges** | Visualize the "Director" node's logic in routing the state to `END` or back to `WRITER`.          |
| **Loops**             | Create a controlled revision cycle that persists until specific quality metrics are met.          |

---

## 3. Functional Requirements

### 3.1 The LangGraph Workflow (The "Brain")

The graph logic must be decoupled from the UI and include the following nodes:

1.  **`dramaturg_node` (RAG):**
    - **Input:** User's scene prompt and selected genre.
    - **Action:** Query ChromaDB/FAISS for genre-specific rules (e.g., "Noir dialogue is sparse and cynical").
    - **Output:** Updates `state["style_guidelines"]`.

2.  **`writer_node` (LLM):**
    - **Input:** Current `draft` and `style_guidelines`.
    - **Action:** Generates or rewrites the screenplay snippet.
    - **Output:** Updates `state["draft"]`.

3.  **`supervisor_node` (Tools):**
    - **Action:** Executes a `character_count_tool` and a `pace_estimation_tool`.
    - **Logic:** The pace tool uses the formula:  
       $$\text{Estimated Minutes} = \frac{\text{Total Words}}{130}$$
    - **Output:** Updates `state["analysis_report"]`.

4.  **`director_node` (Conditional Router):**
    - **Action:** Reviews the `draft` and `analysis_report`.
    - **Edges:** \* If `score >= 8` OR `revision_count >= 3` $\rightarrow$ **END**
      - Otherwise $\rightarrow$ **WRITER** (Loop)

---

## 4. Technical Architecture

### 4.1 State Management

The `TypedDict` must be designed to show data accumulation:

```python
class ScriptState(TypedDict):
    messages: Annotated[list, operator.add]  # Reducer in action
    draft: str
    style_guidelines: str
    analysis_report: dict
    revision_count: int
```

### 4.2 System Components

- **Orchestrator:** LangGraph.
- **LLM:** OpenAI (`gpt-4o` for the Director, `gpt-3.5-turbo` for the Writer).
- **Database:** ChromaDB for RAG storage of screenplay conventions.
- **Frontend:** Streamlit (Separate `app.py`).
- \*\*Use UV instead of pip

---

## 5. UI/UX Design: "IBM Carbon Retro"

The frontend must utilize a structured, high-contrast aesthetic reminiscent of 1980s IBM terminals.

- \*\*Reference design style : https://github.com/timroman234/the-similarity-showdown

### 5.1 Main Interface (The Stage)

- **Visual Style:** Dark mode, #161616 background, #005fb8 accents, Monospace fonts (IBM Plex Mono).
- **Live Script View:** A central "Paper" component that displays the evolving `state["draft"]`.
- **Node Pulse:** A status bar showing the active node: `[SYSTEM]: DRAMATURG IS RETRIEVING GENRE DATA...`

### 5.2 The "Observability" Sidebar

Crucial for the training aspect, the sidebar must contain:

- **State Inspector:** A real-time JSON tree of the current `ScriptState`.
- **Memory Trace:** A scrollable list of the `messages` history (demonstrating the Reducer).
- **Graph Map:** A Mermaid.js diagram of the graph, highlighting the current node in the loop.

---

## 6. Development Milestones

### Phase 1: Core Logic (Week 1)

- Define the LangGraph state and schema.
- Implement `writer_node` and `director_node` with a basic loop.
- Unit test the loop to ensure `revision_count` increments correctly.

### Phase 2: Knowledge & Tools (Week 1.5)

- Integrate OpenAI Embeddings and ChromaDB for the RAG component.
- Build the `pace_estimation_tool` and connect it to the `supervisor_node`.

### Phase 3: The "IBM" Frontend (Week 2)

- Build the Streamlit UI with custom CSS.
- Connect the Streamlit session state to the LangGraph `stream()` method for real-time updates.

---

## 7. Educational Use Case Example

> **Scenario:** A student wants to see how a "Tool" can force a "Loop."
>
> 1. The student sets a target length of 2 minutes.
> 2. The `writer_node` produces a short script.
> 3. The `pace_estimation_tool` calculates 0.5 minutes.
> 4. The `director_node` sees the discrepancy and triggers a loop back to the `writer_node` with the instruction: "Expand the dialogue."
> 5. The student observes the `messages` list growing in the sidebar via the **Reducer**.
