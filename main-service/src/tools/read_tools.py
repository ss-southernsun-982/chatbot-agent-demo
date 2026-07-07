"""Read-only tools that execute immediately without user confirmation."""

import urllib.parse

import httpx
from langchain_core.tools import tool

from src.core.logging import get_logger

logger = get_logger(__name__)


@tool
def web_search(query: str) -> str:
    """Search the web for information using DuckDuckGo Instant Answer API.

    Args:
        query: The search query string.

    Returns:
        Formatted search results or a message if no results found.
    """
    logger.info("web_search called", extra={"query": query})
    try:
        encoded_query = urllib.parse.quote(query)
        url = f"https://api.duckduckgo.com/?q={encoded_query}&format=json&no_html=1"
        response = httpx.get(url, timeout=10.0, follow_redirects=True)
        response.raise_for_status()
        data = response.json()

        results: list[str] = []

        # Abstract (instant answer)
        abstract = data.get("AbstractText", "")
        if abstract:
            results.append(f"**Summary:** {abstract}")
            abstract_source = data.get("AbstractSource", "")
            abstract_url = data.get("AbstractURL", "")
            if abstract_source:
                results.append(f"Source: {abstract_source} ({abstract_url})")

        # Related topics
        related = data.get("RelatedTopics", [])
        if related:
            results.append("\n**Related Topics:**")
            for i, topic in enumerate(related[:5], 1):
                if isinstance(topic, dict):
                    text = topic.get("Text", "")
                    first_url = topic.get("FirstURL", "")
                    if text:
                        results.append(f"{i}. {text}")
                        if first_url:
                            results.append(f"   URL: {first_url}")

        if not results:
            return f"No results found for query: {query}"

        return "\n".join(results)

    except httpx.HTTPStatusError as exc:
        logger.error("web_search HTTP error", extra={"status": exc.response.status_code})
        return f"Search failed with HTTP {exc.response.status_code}. Please try again later."
    except httpx.RequestError as exc:
        logger.error("web_search request error", extra={"error": str(exc)})
        return "Search service is currently unavailable. Please try again later."


@tool
def list_events(date_range: str = "today") -> str:
    """List calendar events for the given date range.

    Args:
        date_range: The date range to query, e.g. 'today', 'tomorrow', 'this week'.

    Returns:
        Formatted string of calendar events.
    """
    logger.info("list_events called", extra={"date_range": date_range})
    # Stub implementation - in production, integrate with calendar API
    # (e.g., Google Calendar, Microsoft Graph API)
    return (
        f"Calendar events for '{date_range}':\n"
        "- No events found.\n"
        "(Calendar integration not yet configured. "
        "Connect a calendar provider in settings to see events.)"
    )
