"""Streamlit UI for the AI Agent.

This module communicates ONLY via HTTP to the FastAPI backend.
It does NOT import any backend modules directly.
"""

import uuid

import httpx
import streamlit as st

API_BASE_URL = "http://localhost:8000"


def _send_message(session_id: str, message: str) -> dict:
    """Send a chat message to the FastAPI backend.

    Args:
        session_id: The current session ID.
        message: The user's message.

    Returns:
        Response dict from the API.

    Raises:
        httpx.HTTPStatusError: If the API returns an error status.
    """
    response = httpx.post(
        f"{API_BASE_URL}/chat",
        json={"session_id": session_id, "message": message},
        timeout=120.0,
    )
    response.raise_for_status()
    return response.json()


def _get_documents(limit: int = 20) -> dict:
    """Fetch the list of indexed documents from the API.

    Args:
        limit: Maximum number of documents to fetch.

    Returns:
        Response dict with 'documents' and 'total' keys.
    """
    try:
        response = httpx.get(
            f"{API_BASE_URL}/documents",
            params={"limit": limit},
            timeout=30.0,
        )
        response.raise_for_status()
        return response.json()
    except httpx.RequestError:
        return {"documents": [], "total": 0}


def _confirm_tool(
    thread_id: str,
    tool_name: str,
    tool_args: dict,
    confirmed: bool,
) -> dict:
    """Confirm or reject a pending write tool.

    Args:
        thread_id: The session/thread ID.
        tool_name: Name of the tool to confirm.
        tool_args: Tool arguments.
        confirmed: Whether the user confirmed the action.

    Returns:
        Response dict from the API.
    """
    response = httpx.post(
        f"{API_BASE_URL}/chat/confirm",
        json={
            "thread_id": thread_id,
            "tool_name": tool_name,
            "tool_args": tool_args,
            "confirmed": confirmed,
        },
        timeout=30.0,
    )
    response.raise_for_status()
    return response.json()


def main() -> None:
    """Render the Streamlit chat interface."""
    st.set_page_config(
        page_title="AI Agent",
        page_icon=":robot_face:",
        layout="wide",
    )
    st.title("AI Agent")

    # Initialize session state
    if "session_id" not in st.session_state:
        st.session_state.session_id = f"session-{uuid.uuid4().hex[:8]}"
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Sidebar
    with st.sidebar:
        st.header("Settings")
        st.text(f"Session: {st.session_state.session_id}")

        if st.button("Clear History"):
            st.session_state.messages = []
            st.rerun()

        st.divider()
        st.header("Documents")

        if st.button("Refresh Documents"):
            with st.spinner("Loading documents..."):
                doc_data = _get_documents()
                documents = doc_data.get("documents", [])
                total = doc_data.get("total", 0)

            st.write(f"Total indexed: {total}")
            if documents:
                for doc in documents:
                    is_latest = doc.get("is_latest", True)
                    marker = " [latest]" if is_latest else " [old]"
                    st.text(f"- {doc['doc_id']}{marker}")
            else:
                st.text("No documents indexed yet.")

        st.divider()
        st.header("About")
        st.markdown(
            "This AI Agent uses hybrid retrieval (ColBERT + graph traversal) "
            "to answer questions about company documents. "
            "Write actions (email, calendar) require confirmation."
        )

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            # Show sources if available
            if msg.get("sources"):
                with st.expander("Sources"):
                    for src in msg["sources"]:
                        doc_id = src.get("doc_id", "unknown")
                        score = src.get("score", 0.0)
                        st.write(f"- {doc_id} (score: {score:.2f})")

            # Show confirmation UI for pending tools
            if msg.get("pending_confirmation"):
                conf = msg["pending_confirmation"]
                st.warning(conf.get("message", "Confirmation required"))
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("Confirm", key=f"confirm_{msg.get('msg_id', '')}"):
                        result = _confirm_tool(
                            thread_id=st.session_state.session_id,
                            tool_name=conf["tool_name"],
                            tool_args=conf["tool_args"],
                            confirmed=True,
                        )
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": result.get("message", "Action confirmed."),
                            }
                        )
                        st.rerun()
                with col2:
                    if st.button("Reject", key=f"reject_{msg.get('msg_id', '')}"):
                        result = _confirm_tool(
                            thread_id=st.session_state.session_id,
                            tool_name=conf["tool_name"],
                            tool_args=conf["tool_args"],
                            confirmed=False,
                        )
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": result.get("message", "Action cancelled."),
                            }
                        )
                        st.rerun()

    # Chat input
    if prompt := st.chat_input("Ask a question..."):
        # Add user message to history
        user_msg = {"role": "user", "content": prompt}
        st.session_state.messages.append(user_msg)

        with st.chat_message("user"):
            st.markdown(prompt)

        # Get response from API
        with st.chat_message("assistant"), st.spinner("Thinking..."):
            try:
                data = _send_message(st.session_state.session_id, prompt)
                answer = data.get("answer", "No response received.")
                sources = data.get("sources", [])
                route = data.get("route", "unknown")

                st.markdown(answer)

                if sources:
                    with st.expander("Sources"):
                        for src in sources:
                            doc_id = src.get("doc_id", "unknown")
                            score = src.get("score", 0.0)
                            st.write(f"- {doc_id} (score: {score:.2f})")

                # Check for pending confirmation
                pending = data.get("pending_confirmation")

                # Add assistant message to history
                assistant_msg: dict = {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "route": route,
                    "msg_id": uuid.uuid4().hex[:8],
                }
                if pending:
                    assistant_msg["pending_confirmation"] = pending

                st.session_state.messages.append(assistant_msg)

            except httpx.HTTPStatusError as exc:
                error_msg = f"API error: {exc.response.status_code}"
                st.error(error_msg)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": error_msg,
                    }
                )
            except httpx.RequestError:
                error_msg = (
                    "Cannot connect to the API server. "
                    "Make sure the FastAPI backend is running on port 8000."
                )
                st.error(error_msg)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": error_msg,
                    }
                )


if __name__ == "__main__":
    main()
