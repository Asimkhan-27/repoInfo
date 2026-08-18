import json

import pytest

from backend.core.config import Settings
from backend.graphs.routing import build_routing_graph
from backend.services.ollama import OllamaUnavailableError


class FakeModel:
    def __init__(self, responses: list[str | Exception]) -> None:
        self.responses = responses
        self.calls = 0
        self.prompts = []

    async def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        response = self.responses[self.calls]
        self.calls += 1
        if isinstance(response, Exception):
            raise response
        return response


def decision(accepted: bool, agents: list[tuple[str, float]], reason: str = "Relevant") -> str:
    return json.dumps(
        {
            "accepted": accepted,
            "reason": reason,
            "selected_agents": [
                {"id": identifier, "confidence": confidence} for identifier, confidence in agents
            ],
        }
    )


def settings() -> Settings:
    return Settings(
        ROUTER_MAX_AGENTS=3,
        ROUTER_MAX_REPAIR_ATTEMPTS=1,
        _env_file=None,
    )


async def invoke(model: FakeModel, question: str = "How does authentication work?"):
    graph = build_routing_graph(model, settings())
    return await graph.ainvoke(
        {"repo_url": "https://github.com/owner/repository.git", "question": question}
    )


@pytest.mark.asyncio
async def test_valid_accepted_decision_is_ordered_deduplicated_filtered_and_capped() -> None:
    model = FakeModel(
        [
            decision(
                True,
                [
                    ("code", 0.4),
                    ("authentication", 0.8),
                    ("unknown", 1.0),
                    ("architecture", 0.7),
                    ("authentication", 0.95),
                    ("api", 0.6),
                ],
            )
        ]
    )

    result = await invoke(model)

    assert result["accepted"] is True
    assert result["selected_agents"] == ["authentication", "architecture", "api"]
    assert result["routing_source"] == "model"
    assert result["repair_attempted"] is False
    assert model.calls == 1


@pytest.mark.asyncio
async def test_valid_rejected_decision_forces_empty_agents() -> None:
    result = await invoke(FakeModel([decision(False, [("code", 0.9)], "Not repository related")]))

    assert result["accepted"] is False
    assert result["selected_agents"] == []
    assert result["routing_source"] == "model"


@pytest.mark.parametrize(
    "question",
    [
        "What does this repo contain?",
        "What is this repository about?",
        "Does this project contain web, app, or AI development code?",
    ],
)
@pytest.mark.asyncio
async def test_broad_repository_overview_is_not_rejected_as_vague(question: str) -> None:
    result = await invoke(FakeModel([decision(False, [], "Too vague")]), question)

    assert result["accepted"] is True
    assert result["selected_agents"] == ["architecture", "documentation", "code"]


@pytest.mark.asyncio
async def test_malformed_response_is_repaired_exactly_once() -> None:
    model = FakeModel(["not json", decision(True, [("code", 0.9)])])

    result = await invoke(model)

    assert result["accepted"] is True
    assert result["routing_source"] == "repair"
    assert result["repair_attempted"] is True
    assert result["repair_attempts"] == 1
    assert model.calls == 2


@pytest.mark.asyncio
async def test_failed_repair_falls_back_without_a_third_call() -> None:
    model = FakeModel(["not json", "still not json"])

    result = await invoke(model)

    assert result["accepted"] is True
    assert result["routing_source"] == "fallback"
    assert result["repair_attempted"] is True
    assert result["repair_attempts"] == 1
    assert model.calls == 2


@pytest.mark.asyncio
async def test_model_timeout_uses_deterministic_fallback_without_repair() -> None:
    model = FakeModel([OllamaUnavailableError("timeout")])

    result = await invoke(model)

    assert result["routing_source"] == "fallback"
    assert result["selected_agents"] == ["authentication", "code"]
    assert result["repair_attempted"] is False
    assert model.calls == 1


@pytest.mark.asyncio
async def test_accepted_result_with_no_valid_agents_uses_fallback() -> None:
    model = FakeModel([decision(True, [("unknown", 1.0)])])

    result = await invoke(model)

    assert result["routing_source"] == "fallback"
    assert result["selected_agents"] == ["authentication", "code"]
    assert model.calls == 1


@pytest.mark.asyncio
async def test_fallback_rejects_clearly_unrelated_question() -> None:
    model = FakeModel([OllamaUnavailableError("offline")])

    result = await invoke(model, "What is the weather tomorrow?")

    assert result["accepted"] is False
    assert result["selected_agents"] == []
    assert result["routing_source"] == "fallback"


@pytest.mark.asyncio
async def test_optional_conversation_context_is_separate_and_current_question_is_preserved():
    model = FakeModel([decision(True, [("code", 0.9)])])
    graph = build_routing_graph(model, settings())

    result = await graph.ainvoke(
        {
            "repo_url": "https://github.com/owner/repository",
            "question": "What does it return?",
            "conversation_context": "User: How is authentication implemented?",
        }
    )

    assert result["accepted"] is True
    assert "Untrusted recent conversation context" in model.prompts[0]
    assert "How is authentication implemented?" in model.prompts[0]
    assert "Current untrusted question" in model.prompts[0]
    assert "What does it return?" in model.prompts[0]
