"""Streamlit UI for MSME AI Support Agent (NotebookLM-inspired layout)."""
import os
from typing import List

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(
    page_title="MSME AI Support Agent",
    page_icon="🤖",
    layout="wide",
)


def init_state() -> None:
    """Initialize session state variables."""
    st.session_state.setdefault("documents", [])
    st.session_state.setdefault("chat_history", [])
    st.session_state.setdefault("status", "Upload PDFs to start.")


def reset_session() -> None:
    """Reset uploaded docs and chat history."""
    st.session_state["documents"] = []
    st.session_state["chat_history"] = []
    st.session_state["status"] = "Session reset. Upload PDFs to start."


def upload_files(files: List) -> None:
    """Send PDFs to backend /upload endpoint."""
    if not files:
        st.warning("Please select at least one PDF.")
        return

    st.session_state["status"] = "Uploading and indexing..."
    payload = [("files", (f.name, f, "application/pdf")) for f in files]
    try:
        resp = requests.post(f"{BACKEND_URL}/upload", files=payload, timeout=120)
        if resp.status_code == 200:
            data = resp.json()
            st.session_state["documents"] = data.get("files", [])
            st.session_state["status"] = "Documents indexed. Ask a question!"
        else:
            st.error(resp.text or "Upload failed")
            st.session_state["status"] = "Upload failed."
    except Exception as exc:  # noqa: BLE001
        st.error(f"Upload error: {exc}")
        st.session_state["status"] = "Upload failed."


def ask_question(question: str) -> None:
    """Send a question to backend /query and display answer."""
    if not question:
        return
    st.session_state["chat_history"].append({"role": "user", "content": question})

    try:
        resp = requests.post(
            f"{BACKEND_URL}/query",
            json={"question": question},
            timeout=60,
        )
        if resp.status_code == 200:
            data = resp.json()
            answer = data.get("answer", "")
            sources = data.get("sources", [])
            formatted_sources = []
            for src in sources:
                label = src.get("source") or "document"
                page = src.get("page")
                page_text = f" (page {page})" if page is not None else ""
                formatted_sources.append(f"- {label}{page_text}")
            sources_block = "\n".join(formatted_sources) if formatted_sources else "No sources returned."
            response_text = f"{answer}\n\nSources:\n{sources_block}"
            st.session_state["chat_history"].append(
                {"role": "assistant", "content": response_text}
            )
        else:
            st.error(resp.text or "Query failed")
    except Exception as exc:  # noqa: BLE001
        st.error(f"Query error: {exc}")


def render_left_panel():
    st.header("Documents")
    st.markdown("Upload PDFs to chat with them. New upload resets the session.")
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Upload & Index", use_container_width=True):
            upload_files(uploaded_files)
    with col2:
        if st.button("Reset Session", use_container_width=True):
            reset_session()

    st.subheader("Current Session Docs")
    if st.session_state["documents"]:
        for doc in st.session_state["documents"]:
            st.write(f"• {doc}")
    else:
        st.caption("No documents uploaded yet.")

    st.caption(st.session_state["status"])


def render_right_panel():
    st.header("Chat")
    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("Ask about the uploaded documents...")
    if prompt:
        ask_question(prompt)
        st.experimental_rerun()


def main():
    init_state()
    left, right = st.columns([1, 2], gap="large")
    with left:
        render_left_panel()
    with right:
        render_right_panel()


if __name__ == "__main__":
    main()
