import pytest
from pydantic import ValidationError

from backend.schemas.planning import MAX_QUESTION_LENGTH, PlanningRequest


@pytest.mark.parametrize(
    ("raw", "normalized"),
    [
        ("https://github.com/owner/repository", "https://github.com/owner/repository"),
        ("https://github.com/owner/repository.git", "https://github.com/owner/repository"),
        ("https://github.com/owner/repository/", "https://github.com/owner/repository"),
    ],
)
def test_valid_repository_urls_are_normalized(raw: str, normalized: str) -> None:
    request = PlanningRequest(repo_url=raw, question="  How does this work?  ")

    assert request.repo_url == normalized
    assert request.question == "How does this work?"


@pytest.mark.parametrize(
    "repo_url",
    [
        "http://github.com/owner/repository",
        "https://gitlab.com/owner/repository",
        "https://user:secret@github.com/owner/repository",
        "https://github.com/owner/repository?tab=readme",
        "https://github.com/owner/repository#readme",
        "https://github.com/owner",
        "https://github.com/owner/repository/issues",
    ],
)
def test_invalid_repository_urls_are_rejected(repo_url: str) -> None:
    with pytest.raises(ValidationError):
        PlanningRequest(repo_url=repo_url, question="Explain the code")


@pytest.mark.parametrize("question", ["", "   ", "x" * (MAX_QUESTION_LENGTH + 1)])
def test_invalid_questions_are_rejected(question: str) -> None:
    with pytest.raises(ValidationError):
        PlanningRequest(repo_url="https://github.com/owner/repository", question=question)
