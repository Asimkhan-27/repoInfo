"""Streamlit session-based repository-selection shell."""

import json
from contextlib import suppress
from uuid import uuid4

import httpx
import streamlit as st

from backend.core.config import get_settings

settings = get_settings()
backend = settings.backend_url.rstrip("/")

st.set_page_config(page_title="RepoInfo", page_icon="\U0001f50e")
st.title("RepoInfo")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid4())
    st.session_state.messages = []
    st.session_state.inspection = None
    st.session_state.repository = None
    st.session_state.processing = False


def prepare(action: str) -> None:
    """Request one explicit repository preparation action."""
    inspection = st.session_state.inspection
    try:
        with st.spinner("Preparing and indexing the repository. This may take time..."):
            response = httpx.post(
                f"{backend}/api/v1/repositories/prepare",
                json={
                    "session_id": st.session_state.session_id,
                    "repo_url": inspection["repo_url"],
                    "action": action,
                },
                timeout=settings.repository_clone_timeout_seconds + 600,
            )
        if response.status_code == 409:
            st.error(
                response.json().get("detail", "The requested action is not currently allowed.")
            )
            return
        response.raise_for_status()
        st.session_state.repository = response.json()
        st.session_state.inspection = None
        st.rerun()
    except httpx.TimeoutException:
        st.error("Repository preparation timed out safely.")
    except (httpx.HTTPError, ValueError):
        st.error("Repository preparation could not be completed safely.")


def stream_answer(question: str) -> dict | None:
    """Consume safe POST-SSE progress and return only the validated completion payload."""
    labels = {
        "cache_check": "Checking answer cache",
        "cache_hit": "Using a validated cached answer",
        "routing": "Routing question",
        "retrieval": "Retrieving repository evidence",
        "specialists_started": "Running selected specialists",
        "specialist_completed": "Specialist analysis completed",
        "specialist_failed": "A specialist failed safely",
        "synthesis": "Synthesizing grounded answer",
        "citation_validation": "Validating citations",
        "heartbeat": "Analysis is still running",
    }
    status_box = st.empty()
    current_event = ""
    with httpx.stream(
        "POST",
        f"{backend}/api/v1/analysis/questions/stream",
        json={"session_id": st.session_state.session_id, "question": question},
        timeout=httpx.Timeout(None),
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if line.startswith("event: "):
                current_event = line.removeprefix("event: ")
                if current_event in labels:
                    status_box.status(labels[current_event], expanded=False)
            elif line.startswith("data: "):
                payload = json.loads(line.removeprefix("data: "))
                if current_event == "completed":
                    status_box.empty()
                    return payload
                if current_event == "error":
                    status_box.empty()
                    raise httpx.HTTPError(str(payload.get("detail", "Analysis failed safely.")))
    status_box.empty()
    return None


if st.session_state.repository is None:
    st.write("Select a public GitHub repository for this temporary browser session.")
    repo_url = st.text_input("GitHub repository URL", placeholder="https://github.com/owner/repo")
    if st.button("Continue", disabled=not repo_url.strip()):
        try:
            response = httpx.post(
                f"{backend}/api/v1/repositories/inspect",
                json={"session_id": st.session_state.session_id, "repo_url": repo_url},
                timeout=10,
            )
            if response.status_code == 422:
                st.error("Enter a valid public HTTPS GitHub repository URL.")
            else:
                response.raise_for_status()
                st.session_state.inspection = response.json()
                st.rerun()
        except (httpx.HTTPError, ValueError):
            st.error("The backend is unavailable or repository inspection failed safely.")

    inspection = st.session_state.inspection
    if inspection:
        st.subheader("Local repository status")
        st.write(inspection["repo_url"])
        if inspection.get("commit_sha"):
            st.write(f"Stored commit: `{inspection['commit_sha']}`")
        if inspection.get("last_refreshed_at"):
            st.write(f"Last refreshed: {inspection['last_refreshed_at']}")
        actions = inspection["allowed_actions"]
        if "clone" in actions and st.button("Clone repository"):
            prepare("clone")
        if "use_existing" in actions and st.button("Use existing copy"):
            prepare("use_existing")
        if "reclone" in actions:
            st.caption("Recloning may take time; the existing valid copy is preserved on failure.")
            if st.button("Reclone latest copy"):
                prepare("reclone")
else:
    repository = st.session_state.repository
    st.success(f"Session repository: {repository['repo_url']}")
    st.write(f"Commit: `{repository['commit_sha']}`")
    st.write(f"Index: {repository['index_result']}")
    st.write(f"Indexed files: {repository['indexed_file_count']}")
    st.write(f"Chunks: {repository['chunk_count']}")
    if st.button("Change repository"):
        with suppress(httpx.HTTPError):
            httpx.delete(
                f"{backend}/api/v1/sessions/{st.session_state.session_id}/repository",
                timeout=5,
            )
        st.session_state.repository = None
        st.session_state.inspection = None
        st.session_state.messages = []
        st.rerun()

    st.subheader("Repository chat")
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message["role"] == "assistant":
                for citation in message.get("citations", []):
                    location = (
                        f"{citation['relative_path']}:{citation['start_line']}-"
                        f"{citation['end_line']}"
                    )
                    suffix = f" - {citation['symbol_name']}" if citation.get("symbol_name") else ""
                    st.caption(f"{location}{suffix}")
                with st.expander("Analysis details"):
                    st.write("Selected:", message.get("selected_specialists", []))
                    st.write("Completed:", message.get("completed_specialists", []))
                    st.write("Skipped/failed:", message.get("failed_specialists", []))
                    for notice in message.get("notices", []):
                        st.warning(notice)
    if question := st.chat_input("Ask about this repository", disabled=st.session_state.processing):
        st.session_state.processing = True
        st.session_state.messages.append({"role": "user", "content": question})
        try:
            answer = stream_answer(question)
            if answer is not None:
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer["answer"],
                        "citations": answer["citations"],
                        "selected_specialists": answer["selected_specialists"],
                        "completed_specialists": answer["completed_specialists"],
                        "failed_specialists": answer["skipped_or_failed_specialists"],
                        "notices": answer["notices"],
                        "cache_hit": answer["cache_hit"],
                    }
                )
                if answer["cache_hit"]:
                    st.toast("Validated answer cache hit")
        except httpx.TimeoutException:
            st.session_state.messages.append(
                {"role": "assistant", "content": "Repository analysis timed out safely."}
            )
        except (httpx.HTTPError, ValueError):
            st.session_state.messages.append(
                {"role": "assistant", "content": "Repository analysis failed safely."}
            )
        finally:
            st.session_state.processing = False
        st.rerun()

st.caption("No login is used. Refreshing clears this session; local clones remain available.")
