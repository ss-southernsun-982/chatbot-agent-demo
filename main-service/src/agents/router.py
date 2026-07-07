"""LangGraph top-level router that classifies queries and dispatches to agent nodes."""

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from src.agents.memory_manager import memory_manager_node
from src.agents.retrieval_qa import retrieval_qa_node
from src.agents.tool_agent import tool_use_node
from src.core.config import settings
from src.core.logging import get_logger
from src.core.state import AgentState

logger = get_logger(__name__)

ROUTE_OPTIONS = (
    "retrieval_qa",
    "tool_use",
    "small_talk",
    "out_of_scope",
    "needs_clarification",
)

CLASSIFICATION_PROMPT = """You are a routing classifier for an internal AI assistant.

Classify the user's message into exactly ONE of these routes:
- retrieval_qa: Questions about company documents, policies, reports, or internal knowledge
- tool_use: Requests to perform actions like sending emails, creating events, searching the web, or listing calendar events
- small_talk: Casual conversation, greetings, thanks, or general chat
- out_of_scope: Questions about topics unrelated to the company (e.g., general trivia, personal advice, coding help unrelated to company work)
- needs_clarification: Ambiguous or unclear requests that need more information

Respond with ONLY the route name, nothing else.

User message: {query}"""


def _get_llm() -> BaseChatModel:
    """Return the configured LLM for classification."""
    if settings.llm_provider == "deepseek":
        return ChatOpenAI(
            model=settings.deepseek_model,
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
            temperature=0,
            max_tokens=20,
        )
    # For Ollama, use ChatOllama with fallback
    try:
        return ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=0,
            num_predict=20,
        )
    except Exception:
        logger.warning("Failed to create ChatOllama, using fallback")
        # Return a mock LLM that always returns a default response
        from langchain_core.language_models import FakeListChatModel
        return FakeListChatModel(responses=["retrieval_qa"])


def _classify_route(query: str) -> str:
    """Use the LLM to classify a query into a route.

    Falls back to 'retrieval_qa' if classification fails.

    Args:
        query: The user's input message.

    Returns:
        One of the route names from ROUTE_OPTIONS.
    """
    llm = _get_llm()
    messages = [
        SystemMessage(content="You are a route classifier. Respond with exactly one route name."),
        HumanMessage(content=CLASSIFICATION_PROMPT.format(query=query)),
    ]

    try:
        response = llm.invoke(messages)
        route = response.content.strip().lower().replace(" ", "_")
        if route in ROUTE_OPTIONS:
            return route
        logger.warning("LLM returned invalid route '%s', defaulting to retrieval_qa", route)
        return "retrieval_qa"
    except Exception:
        logger.exception("Route classification failed, defaulting to retrieval_qa")
        return "retrieval_qa"


def route_query_node(state: AgentState) -> dict[str, Any]:
    """Classify the user's query and set the route in state.

    Args:
        state: Current agent state containing the query.

    Returns:
        Partial state update with the 'route' key.
    """
    query = state["query"]
    route = _classify_route(query)
    logger.info("Route classified as '%s' for query: %s", route, query[:100])
    return {"route": route}


def route_query(state: AgentState) -> str:
    """Return the route string for conditional edge routing.

    Args:
        state: Current agent state.

    Returns:
        The route name as a string.
    """
    return state["route"]


def small_talk_node(state: AgentState) -> dict[str, Any]:
    """Handle casual conversation with a friendly response.

    Args:
        state: Current agent state.

    Returns:
        Partial state update with the answer.
    """
    llm = _get_llm()
    messages = [
        SystemMessage(
            content=(
                "You are a friendly internal AI assistant. "
                "Respond warmly but briefly to the user's casual message."
            )
        ),
        HumanMessage(content=state["query"]),
    ]
    try:
        response = llm.invoke(messages)
        return {"answer": response.content}
    except Exception:
        return {"answer": "Hello! How can I help you today?"}


def out_of_scope_node(state: AgentState) -> dict[str, Any]:
    """Respond when the query is outside the assistant's domain.

    Args:
        state: Current agent state.

    Returns:
        Partial state update with a polite refusal answer.
    """
    return {
        "answer": (
            "I'm sorry, but that question is outside the scope of what I can help with. "
            "I'm designed to assist with company documents, internal tools, and related topics. "
            "Please ask me something related to company knowledge or internal operations."
        )
    }


def needs_clarification_node(state: AgentState) -> dict[str, Any]:
    """Ask the user for clarification when the request is ambiguous.

    Args:
        state: Current agent state.

    Returns:
        Partial state update asking for more details.
    """
    return {
        "answer": (
            "I'd like to help, but I need a bit more information. "
            "Could you please clarify what you're looking for? "
            "For example, specify which document, topic, or action you need."
        )
    }


def response_node(state: AgentState) -> dict[str, Any]:
    """Pass through the final answer. This node exists as the final step before END.

    Args:
        state: Current agent state.

    Returns:
        Empty dict (answer is already set by upstream nodes).
    """
    return {}


def build_router_graph() -> StateGraph:
    """Build the top-level LangGraph router graph.

    Graph flow:
        router -> conditional edge to agent node
        agent node -> memory_manager -> response -> END

    Returns:
        Compiled StateGraph ready for invocation.
    """
    graph = StateGraph(AgentState)

    # Add all nodes
    graph.add_node("router", route_query_node)
    graph.add_node("retrieval_qa", retrieval_qa_node)
    graph.add_node("tool_use", tool_use_node)
    graph.add_node("small_talk", small_talk_node)
    graph.add_node("out_of_scope", out_of_scope_node)
    graph.add_node("needs_clarification", needs_clarification_node)
    graph.add_node("memory_manager", memory_manager_node)
    graph.add_node("response", response_node)

    # Entry point
    graph.set_entry_point("router")

    # Conditional edges from router to agent nodes
    graph.add_conditional_edges(
        "router",
        route_query,
        {
            "retrieval_qa": "retrieval_qa",
            "tool_use": "tool_use",
            "small_talk": "small_talk",
            "out_of_scope": "out_of_scope",
            "needs_clarification": "needs_clarification",
        },
    )

    # All agent nodes flow to memory_manager
    graph.add_edge("retrieval_qa", "memory_manager")
    graph.add_edge("tool_use", "memory_manager")
    graph.add_edge("small_talk", "memory_manager")
    graph.add_edge("out_of_scope", "memory_manager")
    graph.add_edge("needs_clarification", "memory_manager")

    # Memory manager to response to END
    graph.add_edge("memory_manager", "response")
    graph.add_edge("response", END)

    return graph
