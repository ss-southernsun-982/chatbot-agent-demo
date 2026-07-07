"""Chat API endpoints for the AI agent."""

import uuid
from typing import Any

from fastapi import APIRouter, HTTPException
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from src.agents.router import build_router_graph
from src.core.langfuse import create_trace, end_trace, flush
from src.core.logging import get_logger
from src.guardrails.rails import check_input, check_output
from src.memory.short_term import get_checkpointer
from src.tools.write_tools import create_event, send_email

logger = get_logger(__name__)
router = APIRouter()

# Module-level singletons for the compiled graph
_compiled_graph = None
_checkpointer = None


def _get_compiled_graph():
    """Return the compiled LangGraph graph with checkpointer."""
    global _compiled_graph, _checkpointer  # noqa: PLW0603
    if _compiled_graph is None:
        _checkpointer = get_checkpointer()
        graph_builder = build_router_graph()
        _compiled_graph = graph_builder.compile(
            checkpointer=_checkpointer,
            interrupt_before=["tool_use"],
        )
    return _compiled_graph


class ChatRequest(BaseModel):
    """Request body for the chat endpoint."""

    session_id: str
    message: str


class ChatResponse(BaseModel):
    """Response body for the chat endpoint."""

    session_id: str
    answer: str
    sources: list[dict[str, Any]]
    route: str
    trace_id: str


class ConfirmRequest(BaseModel):
    """Request body for confirming a pending write tool execution."""

    thread_id: str
    tool_name: str
    tool_args: dict[str, Any]
    confirmed: bool


@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """Send a chat message to the agent.

    Flow:
    1. Validate input with guardrails
    2. Invoke the agent graph (router -> agent -> memory -> response)
    3. Validate output with guardrails
    4. Return the response
    """
    logger.info("Chat request for session %s", request.session_id)
    trace_id = str(uuid.uuid4())

    # Create Langfuse trace
    trace = create_trace(
        name="chat",
        session_id=request.session_id,
        user_message=request.message,
        metadata={"trace_id": trace_id},
    )

    # 1. Input guardrails
    input_allowed, input_reason = await check_input(request.message)
    if not input_allowed:
        logger.warning("Input blocked for session %s: %s", request.session_id, input_reason)
        end_trace(trace, output={"blocked": True, "reason": input_reason})
        flush()
        return ChatResponse(
            session_id=request.session_id,
            answer=f"Your message was blocked: {input_reason}",
            sources=[],
            route="blocked",
            trace_id=trace_id,
        )

    # 2. Invoke agent graph
    graph = _get_compiled_graph()
    config = {"configurable": {"thread_id": request.session_id}}

    initial_state = {
        "session_id": request.session_id,
        "query": request.message,
        "chat_history": [],
        "long_term_memory_context": "",
        "route": "retrieval_qa",
        "colbert_doc_ids": [],
        "colbert_scores": {},
        "graph_context": "",
        "community_context": "",
        "tool_calls": [],
        "tool_results": [],
        "pending_confirmation": None,
        "final_context": "",
        "answer": "",
    }

    try:
        result = await graph.ainvoke(initial_state, config)
    except Exception as e:
        logger.exception("Agent graph invocation failed for session %s: %s", request.session_id, str(e))
        end_trace(trace, output={"error": "Agent processing failed"})
        flush()
        raise HTTPException(status_code=500, detail=f"Agent processing failed: {str(e)[:200]}") from None

    answer = result.get("answer", "")
    route = result.get("route", "unknown")
    colbert_scores = result.get("colbert_scores", {})

    # Build sources list
    sources = [{"doc_id": doc_id, "score": score} for doc_id, score in colbert_scores.items()]

    # 3. Output guardrails
    output_allowed, output_reason = await check_output(answer)
    if not output_allowed:
        logger.warning("Output blocked for session %s: %s", request.session_id, output_reason)
        answer = "I apologize, but I cannot provide that response. Please rephrase your question."
        sources = []

    # End Langfuse trace
    end_trace(
        trace,
        output={"answer": answer, "route": route, "sources_count": len(sources)},
        metadata={"trace_id": trace_id},
    )
    flush()

    logger.info(
        "Chat response for session %s (route=%s, sources=%d)",
        request.session_id,
        route,
        len(sources),
    )

    return ChatResponse(
        session_id=request.session_id,
        answer=answer,
        sources=sources,
        route=route,
        trace_id=trace_id,
    )


@router.get("/{session_id}/history")
async def get_history(session_id: str) -> dict[str, Any]:
    """Get chat history for a session.

    Args:
        session_id: The session/thread ID.

    Returns:
        Dict containing the session_id and list of messages.
    """
    checkpointer = get_checkpointer()
    config = {"configurable": {"thread_id": session_id}}

    try:
        state = checkpointer.get(config)
        messages: list[dict[str, str]] = []
        if state is not None and hasattr(state, "channel_values"):
            chat_history = state.channel_values.get("chat_history", [])
            for msg in chat_history:
                if isinstance(msg, dict):
                    messages.append(msg)
                elif hasattr(msg, "content"):
                    role = "assistant" if isinstance(msg, AIMessage) else "user"
                    messages.append({"role": role, "content": msg.content})
        return {"session_id": session_id, "messages": messages}
    except Exception:
        logger.warning("No history found for session %s", session_id)
        return {"session_id": session_id, "messages": []}


@router.post("/confirm")
async def confirm_tool(request: ConfirmRequest) -> dict[str, Any]:
    """Confirm or reject a pending write tool execution.

    When a write tool (send_email, create_event) is called, the graph pauses
    with interrupt_before. This endpoint resumes the graph with the user's
    confirmation decision.

    Args:
        request: Confirmation details including tool name, args, and decision.

    Returns:
        Dict with the result of the tool execution or rejection message.
    """
    logger.info(
        "Tool confirmation for thread %s: tool=%s confirmed=%s",
        request.thread_id,
        request.tool_name,
        request.confirmed,
    )

    if not request.confirmed:
        return {
            "status": "rejected",
            "message": f"Tool '{request.tool_name}' was not confirmed by the user.",
        }

    # Execute the confirmed write tool
    tool_map = {
        "send_email": send_email,
        "create_event": create_event,
    }

    tool_fn = tool_map.get(request.tool_name)
    if tool_fn is None:
        raise HTTPException(status_code=400, detail=f"Unknown tool: {request.tool_name}")

    try:
        result = tool_fn.invoke(request.tool_args)
        return {"status": "executed", "message": result}
    except Exception:
        logger.exception("Tool execution failed: %s", request.tool_name)
        raise HTTPException(
            status_code=500, detail=f"Tool execution failed: {request.tool_name}"
        ) from None
