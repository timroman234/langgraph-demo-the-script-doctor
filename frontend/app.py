"""Script Doctor - LangGraph Training Engine Frontend.

An educational "glass-box" application that teaches LangGraph internals
through a screenplay revision workflow with full observability.

Run with:
    cd frontend
    streamlit run app.py
"""

import sys
from pathlib import Path

# Add src to path for imports
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

import streamlit as st
from streamlit_mermaid import st_mermaid

from components import (
    get_graph_mermaid,
    render_empty_state,
    render_health_indicator,
    render_memory_trace,
    render_state_inspector,
)
from config import config
from styles import get_carbon_css

from script_doctor.state import create_initial_state
from script_doctor.graph import create_graph

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title=config.app_title,
    page_icon=config.page_icon,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(get_carbon_css(), unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------

_DEFAULTS: dict = {
    "current_state": None,
    "is_running": False,
    "active_node": None,
    "execution_history": [],  # List of (node_name, state_snapshot) tuples
}
for key, default in _DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ---------------------------------------------------------------------------
# Sidebar with observability panels
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## Graph Workflow")

    # Mermaid graph visualization — full size, no scroll
    mermaid_code = get_graph_mermaid(st.session_state.active_node)
    st_mermaid(mermaid_code, height=450)

    st.markdown("---")

    # Health indicator
    st.markdown(render_health_indicator(True), unsafe_allow_html=True)

    # Reset button
    if st.button("Reset", use_container_width=True):
        for key, default in _DEFAULTS.items():
            st.session_state[key] = default
        st.rerun()

# ---------------------------------------------------------------------------
# Main area - header
# ---------------------------------------------------------------------------

st.title(config.app_title)
st.markdown(f'<p class="subtitle">{config.app_subtitle}</p>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Input form
# ---------------------------------------------------------------------------

col1, col2 = st.columns([1, 3])

with col1:
    genre = st.selectbox(
        "Genre",
        options=config.genres,
        format_func=lambda x: x.capitalize(),
        index=0,
    )

with col2:
    scene_prompt = st.text_area(
        "Scene Description",
        placeholder=config.input_placeholder,
        height=100,
        label_visibility="collapsed",
    )

generate_btn = st.button("Generate & Revise", type="primary", use_container_width=False)

# Show example prompts if no state
if not st.session_state.current_state and not scene_prompt:
    st.markdown(render_empty_state(examples=config.example_queries), unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Main content area with columns
# ---------------------------------------------------------------------------

if st.session_state.current_state or generate_btn:
    main_col, observe_col = st.columns([2, 1])

    with main_col:
        st.markdown("### Screenplay Draft")

        # Run the graph if generate was clicked
        if generate_btn and scene_prompt.strip():
            st.session_state.is_running = True
            st.session_state.execution_history = []
            st.session_state.current_state = None

            # Create and run graph
            graph = create_graph()
            initial_state = create_initial_state(scene_prompt.strip(), genre)

            # Create placeholder for live updates
            status_placeholder = st.empty()
            draft_placeholder = st.empty()

            try:
                # Stream through the graph
                for state in graph.stream(initial_state, stream_mode="values"):
                    st.session_state.current_state = dict(state)

                    # Determine current node from messages
                    messages = state.get("messages", [])
                    if messages:
                        last_msg = messages[-1].lower()
                        if "[dramaturg]" in last_msg:
                            st.session_state.active_node = "dramaturg"
                        elif "[writer]" in last_msg:
                            st.session_state.active_node = "writer"
                        elif "[supervisor]" in last_msg:
                            st.session_state.active_node = "supervisor"
                        elif "[director]" in last_msg:
                            st.session_state.active_node = "director"

                        # Track execution history
                        if st.session_state.active_node:
                            st.session_state.execution_history.append(
                                (st.session_state.active_node, dict(state))
                            )

                    # Update status
                    status_placeholder.markdown(
                        f"**[SYSTEM]:** {st.session_state.active_node.upper() if st.session_state.active_node else 'STARTING'}..."
                    )

                    # Update draft display
                    draft = state.get("draft", "")
                    if draft:
                        draft_placeholder.markdown(
                            f'<div class="draft-paper">{draft}</div>',
                            unsafe_allow_html=True
                        )

                status_placeholder.markdown("**[SYSTEM]:** Complete!")
                st.session_state.is_running = False
                st.session_state.active_node = None

            except Exception as e:
                status_placeholder.error(f"Error: {str(e)}")
                st.session_state.is_running = False

        # Display current draft if exists
        elif st.session_state.current_state:
            draft = st.session_state.current_state.get("draft", "")
            if draft:
                st.markdown(
                    f'<div class="draft-paper">{draft}</div>',
                    unsafe_allow_html=True
                )

    with observe_col:
        # State Inspector
        st.markdown("### State Inspector")
        with st.expander("ScriptState", expanded=True):
            if st.session_state.current_state:
                st.markdown(
                    render_state_inspector(st.session_state.current_state),
                    unsafe_allow_html=True
                )
            else:
                st.caption("State will appear after generation starts.")

        # Memory Trace (Reducer Demo)
        st.markdown("### Memory Trace")
        st.caption("Demonstrates Reducer accumulation")
        with st.expander("Messages History", expanded=True):
            if st.session_state.current_state:
                messages = st.session_state.current_state.get("messages", [])
                st.markdown(render_memory_trace(messages), unsafe_allow_html=True)
            else:
                st.caption("Messages will accumulate here.")

        # Style Guidelines (RAG Demo)
        st.markdown("### RAG Context")
        st.caption("Retrieved from ChromaDB")
        with st.expander("Style Guidelines", expanded=False):
            if st.session_state.current_state:
                guidelines = st.session_state.current_state.get("style_guidelines", "")
                if guidelines:
                    st.text(guidelines[:500] + "..." if len(guidelines) > 500 else guidelines)
                else:
                    st.caption("No guidelines retrieved.")
            else:
                st.caption("Guidelines will appear after RAG retrieval.")

# ---------------------------------------------------------------------------
# Footer with educational info
# ---------------------------------------------------------------------------

st.markdown("---")

with st.expander("LangGraph Concepts Demonstrated"):
    st.markdown("""
**Reducers**: The `messages` list uses `Annotated[list, operator.add]` to accumulate
entries from each node. Watch the Memory Trace panel to see messages grow.

**Vector RAG**: The Dramaturg node queries ChromaDB for genre-specific style guidelines
using OpenAI embeddings. Check the RAG Context panel to see retrieved content.

**Tools**: The Supervisor node executes `word_count`, `character_count`, and
`pace_estimation` tools. Results appear in the State Inspector.

**Conditional Edges**: The Director node evaluates quality (1-10) and routes to
either the Writer (for revision) or END. Logic: `quality >= 8 OR revisions >= 3`.

**Loops**: The workflow can loop up to 3 times, visible in the revision count
and accumulated messages.
""")
