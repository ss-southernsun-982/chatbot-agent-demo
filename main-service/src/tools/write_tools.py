"""Write tools that require user confirmation before execution.

These tools are routed through the write_tool_node with interrupt_before,
so the graph pauses and waits for explicit user confirmation.
"""

from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel

from src.core.logging import get_logger

logger = get_logger(__name__)


class PendingConfirmation(BaseModel):
    """Represents a tool call awaiting user confirmation."""

    tool_name: str
    tool_args: dict[str, Any]
    message: str
    thread_id: str


@tool
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email to the specified recipient.

    This tool requires user confirmation before execution.

    Args:
        to: Email address of the recipient.
        subject: Subject line of the email.
        body: Body content of the email.

    Returns:
        Confirmation message indicating the email was sent.
    """
    logger.info("send_email executed", extra={"to": to, "subject": subject})
    # Stub - in production, integrate with email API
    # (e.g., SMTP, SendGrid, Microsoft Graph API)
    return f"Email sent to {to} with subject '{subject}'"


@tool
def create_event(
    title: str,
    start_time: str,
    end_time: str,
    description: str = "",
) -> str:
    """Create a calendar event.

    This tool requires user confirmation before execution.

    Args:
        title: Title of the event.
        start_time: Start time in ISO 8601 format (e.g., '2026-07-07T10:00').
        end_time: End time in ISO 8601 format (e.g., '2026-07-07T11:00').
        description: Optional description of the event.

    Returns:
        Confirmation message indicating the event was created.
    """
    logger.info(
        "create_event executed",
        extra={"title": title, "start": start_time, "end": end_time},
    )
    # Stub - in production, integrate with calendar API
    return f"Event '{title}' created from {start_time} to {end_time}"
