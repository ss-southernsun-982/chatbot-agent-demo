"""Tool-use agent with read/write separation.

Read-only tools execute immediately.
Write tools require user confirmation via interrupt_before.
"""

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from src.core.config import settings
from src.core.logging import get_logger
from src.core.state import AgentState
from src.tools.read_tools import list_events, web_search
from src.tools.write_tools import PendingConfirmation, create_event, send_email

logger = get_logger(__name__)

# Tool registries
READ_TOOLS = [web_search, list_events]
WRITE_TOOLS = [send_email, create_event]
ALL_TOOLS = READ_TOOLS + WRITE_TOOLS

# Tool name -> function mapping
TOOL_MAP = {tool.name: tool for tool in ALL_TOOLS}


def _get_llm() -> BaseChatModel:
    """Return the configured LLM with bound tools."""
    if settings.llm_provider == "deepseek":
        return ChatOpenAI(
            model=settings.deepseek_model,
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
            temperature=0,
        ).bind_tools(ALL_TOOLS)
    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=0,
    ).bind_tools(ALL_TOOLS)


def _execute_read_tool(tool_name: str, tool_args: dict[str, Any]) -> str:
    """Execute a read-only tool immediately.

    Args:
        tool_name: Name of the tool to execute.
        tool_args: Arguments to pass to the tool.

    Returns:
        The tool's output as a string.
    """
    tool_fn = TOOL_MAP.get(tool_name)
    if tool_fn is None:
        return f"Unknown tool: {tool_name}"
    try:
        return tool_fn.invoke(tool_args)
    except Exception:
        logger.exception("Read tool '%s' execution failed", tool_name)
        return f"Error executing tool '{tool_name}'."


def _is_write_tool(tool_name: str) -> bool:
    """Check if a tool is a write tool requiring confirmation.

    Args:
        tool_name: The tool name to check.

    Returns:
        True if the tool is a write tool.
    """
    return tool_name in {t.name for t in WRITE_TOOLS}


def tool_use_node(state: AgentState) -> dict[str, Any]:
    """Handle tool-use requests with read/write separation.

    Read-only tools execute immediately.
    Write tools create a PendingConfirmation for interrupt_before handling.

    Args:
        state: Current agent state containing the query.

    Returns:
        Partial state update with tool_calls, tool_results, and optionally
        pending_confirmation for write tools.
    """
    query = state["query"]
    chat_history = state.get("chat_history", [])

    logger.info("Tool agent processing query: %s", query[:100])

    # Build messages for the LLM
    system_prompt = (
        "You are an AI assistant with access to the following tools:\n"
        "- web_search: Search the web for information\n"
        "- list_events: List calendar events for a date range\n"
        "- send_email: Send an email (requires confirmation)\n"
        "- create_event: Create a calendar event (requires confirmation)\n\n"
        "Use the appropriate tool based on the user's request. "
        "Only call one tool at a time."
    )

    messages = [SystemMessage(content=system_prompt)]
    for msg in chat_history[-6:]:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "user":
            messages.append(HumanMessage(content=content))
        else:
            messages.append(AIMessage(content=content))
    messages.append(HumanMessage(content=query))

    # Invoke LLM with tools
    llm = _get_llm()
    try:
        response = llm.invoke(messages)
    except Exception:
        logger.exception("LLM tool invocation failed")
        return {
            "answer": "I encountered an error while processing your request. Please try again.",
            "tool_calls": [],
            "tool_results": [],
        }

    # Process tool calls from the response
    tool_calls: list[dict[str, Any]] = []
    tool_results: list[dict[str, Any]] = []
    pending_confirmation: dict[str, Any] | None = None

    if hasattr(response, "tool_calls") and response.tool_calls:
        for tc in response.tool_calls:
            tool_name = tc["name"]
            tool_args = tc["args"]
            tool_call_id = tc.get("id", "")

            logger.info("Tool call: %s(%s)", tool_name, tool_args)

            tool_calls.append(
                {
                    "id": tool_call_id,
                    "name": tool_name,
                    "args": tool_args,
                }
            )

            if _is_write_tool(tool_name):
                # Write tool: create pending confirmation, do NOT execute yet
                confirmation = PendingConfirmation(
                    tool_name=tool_name,
                    tool_args=tool_args,
                    message=(
                        f"The assistant wants to execute '{tool_name}' with these arguments:\n"
                        f"{tool_args}\n\n"
                        "Do you want to proceed? (yes/no)"
                    ),
                    thread_id=state.get("session_id", ""),
                )
                pending_confirmation = confirmation.model_dump()
                logger.info("Write tool '%s' requires confirmation", tool_name)
            else:
                # Read tool: execute immediately
                result = _execute_read_tool(tool_name, tool_args)
                tool_results.append(
                    {
                        "tool_call_id": tool_call_id,
                        "name": tool_name,
                        "result": result,
                    }
                )

        # Build answer from tool results
        if tool_results and not pending_confirmation:
            result_text = "\n\n".join(f"**{r['name']}**: {r['result']}" for r in tool_results)
            answer = f"Here are the results:\n\n{result_text}"
        elif pending_confirmation:
            answer = pending_confirmation["message"]
        else:
            answer = response.content if response.content else "No tool calls were made."
    else:
        # No tool calls - the LLM responded directly
        answer = response.content if response.content else "I'm not sure how to help with that."

    return {
        "tool_calls": tool_calls,
        "tool_results": tool_results,
        "pending_confirmation": pending_confirmation,
        "answer": answer,
    }
