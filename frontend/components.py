"""Reusable UI rendering components for Script Doctor frontend."""

import json
from html import escape
from typing import Any


def render_node_status(node_name: str, status: str = "pending") -> str:
    """Render a node status indicator.

    Args:
        node_name: Name of the node (dramaturg, writer, supervisor, director)
        status: 'pending', 'active', or 'completed'
    """
    status_class = status if status in ("active", "completed") else ""
    icons = {
        "dramaturg": "\U0001F4DA",  # Books
        "writer": "\u270D\uFE0F",   # Writing hand
        "supervisor": "\U0001F4CA",  # Chart
        "director": "\U0001F3AC",   # Clapper
    }
    icon = icons.get(node_name.lower(), "\u25CF")

    return (
        f'<div class="node-status {status_class}">'
        f'{icon} {escape(node_name.upper())}'
        f'</div>'
    )


def render_state_inspector(state: dict[str, Any]) -> str:
    """Render the state inspector panel showing current ScriptState.

    Args:
        state: The current ScriptState dictionary
    """
    html_parts = []

    # Define which keys to show and how
    display_config = {
        "revision_count": ("Revision", lambda v: f"{v} / 3"),
        "selected_genre": ("Genre", lambda v: v.upper()),
        "director_decision": ("Decision", lambda v: v[:50] + "..." if len(str(v)) > 50 else v),
    }

    for key, (label, formatter) in display_config.items():
        value = state.get(key, "")
        if value or value == 0:
            formatted = formatter(value)
            html_parts.append(
                f'<div class="state-key">{escape(label)}</div>'
                f'<div class="state-value">{escape(str(formatted))}</div>'
            )

    # Analysis report (if present)
    analysis = state.get("analysis_report", {})
    if analysis and analysis.get("word_count"):
        html_parts.append('<div class="state-key">Analysis</div>')
        metrics = []
        if "word_count" in analysis:
            metrics.append(f"Words: {analysis['word_count']}")
        if "pace" in analysis and isinstance(analysis["pace"], dict):
            pace = analysis["pace"]
            if "estimated_minutes" in pace:
                metrics.append(f"Est. Runtime: {pace['estimated_minutes']} min")
            if "pace_rating" in pace:
                metrics.append(f"Pace: {pace['pace_rating']}")
        html_parts.append(f'<div class="state-value">{escape(", ".join(metrics))}</div>')

    return "\n".join(html_parts)


def render_memory_trace(messages: list[str]) -> str:
    """Render the memory trace showing accumulated messages.

    Args:
        messages: List of log messages from state['messages']
    """
    if not messages:
        return '<div class="message-trace system">No messages yet</div>'

    html_parts = []
    for msg in messages:
        # Determine message type from prefix
        msg_lower = msg.lower()
        if "[system]" in msg_lower:
            msg_class = "system"
        elif "[dramaturg]" in msg_lower:
            msg_class = "dramaturg"
        elif "[writer]" in msg_lower:
            msg_class = "writer"
        elif "[supervisor]" in msg_lower:
            msg_class = "supervisor"
        elif "[director]" in msg_lower:
            msg_class = "director"
        else:
            msg_class = "system"

        html_parts.append(
            f'<div class="message-trace {msg_class}">{escape(msg)}</div>'
        )

    return "\n".join(html_parts)


def render_tool_card(tool: dict[str, Any]) -> str:
    """Return an HTML tool card showing tool name and arguments."""
    tool_name = escape(str(tool.get("tool_name") or tool.get("name", "unknown")))
    args = tool.get("args", {})

    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {"input": args}

    args_html = ""
    if isinstance(args, dict):
        for key, value in args.items():
            display_value = str(value)
            if len(display_value) > 80:
                display_value = display_value[:77] + "..."
            args_html += (
                f'<div style="font-size: 0.7rem; color: #525252;">'
                f'<span style="color: #6f6f6f;">{escape(key)}:</span> '
                f"{escape(display_value)}"
                f"</div>"
            )

    return (
        f'<div style="background: #fff; border: 1px solid #e0e0e0; '
        f'padding: 0.5rem 0.75rem; margin-bottom: 0.25rem;">'
        f'<div style="font-family: monospace; font-size: 0.75rem; '
        f'color: #0f62fe; font-weight: 500;">{tool_name}</div>'
        f"{args_html}"
        f"</div>"
    )


def render_health_indicator(status: bool = True) -> str:
    """Render health status indicator.

    Args:
        status: True if healthy, False otherwise
    """
    if status:
        return (
            '<div class="health-indicator">'
            '<span class="dot-ok">\u25cf</span> Graph Ready'
            "</div>"
        )
    return (
        '<div class="health-indicator">'
        '<span class="dot-err">\u25cf</span> Not Ready'
        "</div>"
    )


def render_empty_state(
    title: str = "Create a screenplay scene",
    description: str = "Select a genre and describe your scene below.",
    examples: list[str] | None = None,
) -> str:
    """Render the empty state placeholder shown before any query.

    Args:
        title: Heading text for the empty state.
        description: Subheading description text.
        examples: Optional list of example queries to display.
    """
    example_html = ""
    if examples:
        example_html = "\n".join(
            f'<div style="font-size: 0.8rem; color: #525252; background: #f4f4f4; '
            f'padding: 0.4rem 0.75rem; margin: 0.25rem 0; border-left: 2px solid #0f62fe;">'
            f'{escape(q)}</div>'
            for q in examples
        )

    return (
        '<div style="text-align: center; padding: 2rem 1rem;">'
        f'<div style="font-size: 1.1rem; font-weight: 500; color: #161616; '
        f'margin-bottom: 0.5rem;">{escape(title)}</div>'
        f'<div style="font-size: 0.875rem; color: #525252; margin-bottom: 1.5rem;">'
        f'{escape(description)}</div>'
        f"{example_html}"
        "</div>"
    )


def get_graph_mermaid(active_node: str | None = None) -> str:
    """Get Mermaid diagram with optional active node highlighting.

    Args:
        active_node: Currently active node name to highlight
    """
    # Base styles for each node
    styles = {
        "dramaturg": "fill:#4589ff,stroke:#0043ce,color:#fff",
        "writer": "fill:#24a148,stroke:#198038,color:#fff",
        "supervisor": "fill:#f1c21b,stroke:#d2a106,color:#000",
        "director": "fill:#da1e28,stroke:#a2191f,color:#fff",
    }

    # Override active node style
    if active_node and active_node.lower() in styles:
        styles[active_node.lower()] = "fill:#6929c4,stroke:#491d8b,color:#fff,stroke-width:3px"

    return f"""
graph TD
    START((Start)) --> DRAMATURG[Dramaturg<br/>RAG Retrieval]
    DRAMATURG --> WRITER[Writer<br/>GPT-3.5-turbo]
    WRITER --> SUPERVISOR[Supervisor<br/>Tool Analysis]
    SUPERVISOR --> DIRECTOR[Director<br/>GPT-4o Evaluation]
    DIRECTOR -->|quality >= 8 OR<br/>revisions >= 3| END((End))
    DIRECTOR -->|needs revision| WRITER

    style DRAMATURG {styles['dramaturg']}
    style WRITER {styles['writer']}
    style SUPERVISOR {styles['supervisor']}
    style DIRECTOR {styles['director']}
    style START fill:#6929c4,stroke:#491d8b,color:#fff
    style END fill:#6929c4,stroke:#491d8b,color:#fff
"""
