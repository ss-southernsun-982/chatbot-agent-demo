"""Tests for tool execution (read and write tools)."""

from src.tools.read_tools import list_events, web_search
from src.tools.write_tools import PendingConfirmation, create_event, send_email


def test_web_search_returns_string() -> None:
    """Test that web_search returns a string result."""
    result = web_search.invoke("test query")
    assert isinstance(result, str)
    assert len(result) > 0


def test_web_search_handles_empty_query() -> None:
    """Test that web_search handles an empty query gracefully."""
    result = web_search.invoke("")
    assert isinstance(result, str)


def test_list_events_returns_string() -> None:
    """Test that list_events returns a string result."""
    result = list_events.invoke("today")
    assert isinstance(result, str)
    assert len(result) > 0


def test_list_events_default_date_range() -> None:
    """Test that list_events works with default date range."""
    result = list_events.invoke("")
    assert isinstance(result, str)


def test_send_email_returns_string() -> None:
    """Test that send_email returns a string with email confirmation."""
    result = send_email.invoke(
        {
            "to": "test@example.com",
            "subject": "Test Subject",
            "body": "Hello, this is a test.",
        }
    )
    assert isinstance(result, str)
    assert "test@example.com" in result


def test_create_event_returns_string() -> None:
    """Test that create_event returns a string with event confirmation."""
    result = create_event.invoke(
        {
            "title": "Team Meeting",
            "start_time": "2026-07-07T10:00",
            "end_time": "2026-07-07T11:00",
        }
    )
    assert isinstance(result, str)
    assert "Team Meeting" in result


def test_create_event_with_description() -> None:
    """Test that create_event works with an optional description."""
    result = create_event.invoke(
        {
            "title": "Sprint Planning",
            "start_time": "2026-07-07T14:00",
            "end_time": "2026-07-07T15:00",
            "description": "Review backlog and plan next sprint",
        }
    )
    assert isinstance(result, str)
    assert "Sprint Planning" in result


def test_pending_confirmation_model() -> None:
    """Test that PendingConfirmation model validates correctly."""
    confirmation = PendingConfirmation(
        tool_name="send_email",
        tool_args={"to": "test@example.com", "subject": "Test", "body": "Hello"},
        message="Do you want to send this email?",
        thread_id="session-abc123",
    )
    assert confirmation.tool_name == "send_email"
    assert confirmation.thread_id == "session-abc123"
    assert "to" in confirmation.tool_args


def test_pending_confirmation_serialization() -> None:
    """Test that PendingConfirmation can be serialized to dict."""
    confirmation = PendingConfirmation(
        tool_name="create_event",
        tool_args={
            "title": "Meeting",
            "start_time": "2026-07-07T10:00",
            "end_time": "2026-07-07T11:00",
        },
        message="Confirm event creation?",
        thread_id="session-xyz",
    )
    data = confirmation.model_dump()
    assert isinstance(data, dict)
    assert data["tool_name"] == "create_event"
    assert "tool_args" in data
    assert "message" in data
    assert "thread_id" in data


def test_tool_names() -> None:
    """Test that tools have the expected names."""
    assert web_search.name == "web_search"
    assert list_events.name == "list_events"
    assert send_email.name == "send_email"
    assert create_event.name == "create_event"


def test_tool_descriptions() -> None:
    """Test that all tools have descriptions."""
    assert web_search.description
    assert list_events.description
    assert send_email.description
    assert create_event.description
