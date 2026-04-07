"""LangGraph workflow assembly for the screenplay revision system.

This module demonstrates:
- StateGraph construction with typed state
- Node registration and edge definition
- Conditional routing with edge functions
- Graph compilation and streaming
"""

from langgraph.graph import StateGraph, START, END

from script_doctor.state import ScriptState
from script_doctor.nodes.dramaturg import dramaturg_node
from script_doctor.nodes.writer import writer_node
from script_doctor.nodes.supervisor import supervisor_node
from script_doctor.nodes.director import director_node, should_continue


def create_graph() -> StateGraph:
    """Create and compile the screenplay revision workflow graph.

    Workflow:
    START → dramaturg → writer → supervisor → director → [conditional]
                                                              ↓
                                                    writer (loop) OR END

    Returns:
        Compiled StateGraph ready for execution
    """
    # Initialize the graph with our state schema
    workflow = StateGraph(ScriptState)

    # Add all nodes
    workflow.add_node("dramaturg", dramaturg_node)
    workflow.add_node("writer", writer_node)
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("director", director_node)

    # Define the edges (workflow flow)
    workflow.add_edge(START, "dramaturg")  # Start with RAG retrieval
    workflow.add_edge("dramaturg", "writer")  # Then generate/revise
    workflow.add_edge("writer", "supervisor")  # Analyze the draft
    workflow.add_edge("supervisor", "director")  # Evaluate quality

    # Conditional routing from director
    workflow.add_conditional_edges(
        "director",
        should_continue,
        {
            "writer": "writer",  # Continue revising
            "end": END           # Finish workflow
        }
    )

    # Compile the graph
    graph = workflow.compile()

    return graph


def get_graph_mermaid() -> str:
    """Get the Mermaid diagram representation of the workflow.

    Returns:
        Mermaid diagram string for visualization
    """
    return """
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
"""


# Convenience function for running the graph
def run_screenplay_revision(scene_prompt: str, genre: str, stream: bool = True):
    """Run the screenplay revision workflow.

    Args:
        scene_prompt: Description of the scene to generate
        genre: Genre selection (noir, comedy, drama, thriller)
        stream: Whether to yield intermediate states

    Yields:
        State updates as the workflow progresses (if stream=True)

    Returns:
        Final state (if stream=False)
    """
    from script_doctor.state import create_initial_state

    graph = create_graph()
    initial_state = create_initial_state(scene_prompt, genre)

    if stream:
        for state in graph.stream(initial_state, stream_mode="values"):
            yield state
    else:
        return graph.invoke(initial_state)
