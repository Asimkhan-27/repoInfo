from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_repository_form_and_bound_chat_render_without_mojibake():
    app = AppTest.from_file("frontend/app.py").run(timeout=20)
    assert not app.exception
    assert app.title[0].value == "RepoInfo"
    assert app.text_input[0].label == "GitHub repository URL"
    assert [button.label for button in app.button] == ["Continue"]

    app.session_state["repository"] = {
        "repo_url": "https://github.com/owner/repository",
        "commit_sha": "a" * 40,
        "index_result": "reused",
        "indexed_file_count": 2,
        "chunk_count": 3,
    }
    app.session_state["messages"] = [
        {"role": "user", "content": "How does authentication work?"},
        {
            "role": "assistant",
            "content": "It validates an API key.",
            "citations": [
                {
                    "relative_path": "auth.py",
                    "start_line": 1,
                    "end_line": 2,
                    "symbol_name": "authenticate",
                }
            ],
            "selected_specialists": ["authentication"],
            "completed_specialists": ["authentication"],
            "failed_specialists": [],
            "notices": [],
            "cache_hit": True,
        },
    ]
    app.run(timeout=20)

    assert not app.exception
    assert [button.label for button in app.button] == ["Change repository"]
    assert [message.name for message in app.chat_message] == ["user", "assistant"]
    assert app.chat_input[0].placeholder == "Ask about this repository"
    assert "auth.py:1-2 - authenticate" in [caption.value for caption in app.caption]

    source = Path("frontend/app.py").read_text(encoding="utf-8")
    for label in (
        "Preparing and indexing the repository",
        "Checking answer cache",
        "Routing question",
        "Retrieving repository evidence",
        "Running selected specialists",
        "Synthesizing grounded answer",
        "Validating citations",
        "Validated answer cache hit",
    ):
        assert label in source
