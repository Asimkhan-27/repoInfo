from backend.schemas.repositories import SessionQuestionRequest


def test_question_contract_uses_session_id_without_repository_url() -> None:
    fields = SessionQuestionRequest.model_fields

    assert "session_id" in fields
    assert "question" in fields
    assert "repo_url" not in fields
