"""Pure helpers used by routing graph nodes."""

import json

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from backend.specialists import SPECIALIST_IDS


class AgentDecision(BaseModel):
    """One model-proposed specialist."""

    model_config = ConfigDict(extra="forbid", strict=True)

    id: str
    confidence: float = Field(ge=0, le=1)


class RouterDecision(BaseModel):
    """Strict model response for combined guard and routing."""

    model_config = ConfigDict(extra="forbid", strict=True)

    accepted: bool
    reason: str = Field(min_length=1, max_length=300)
    selected_agents: list[AgentDecision]


def parse_router_decision(raw: str, max_agents: int) -> tuple[bool, str, list[str], bool]:
    """Strictly parse, filter, deduplicate, order, and cap a model decision."""
    text = raw.strip()
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = "\n".join(lines[1:-1]).strip()
    try:
        decision = RouterDecision.model_validate(json.loads(text))
    except (json.JSONDecodeError, ValidationError) as exc:
        raise ValueError(str(exc)) from exc

    reason = " ".join(decision.reason.split())[:300]
    if not decision.accepted:
        return False, reason, [], False

    confidence_by_id: dict[str, float] = {}
    for agent in decision.selected_agents:
        if agent.id in SPECIALIST_IDS:
            confidence_by_id[agent.id] = max(confidence_by_id.get(agent.id, 0), agent.confidence)
    selected = [
        identifier
        for identifier, _ in sorted(confidence_by_id.items(), key=lambda item: (-item[1], item[0]))[
            :max_agents
        ]
    ]
    return True, reason, selected, not selected


def deterministic_fallback(question: str, max_agents: int) -> tuple[bool, str, list[str]]:
    """Route safely without a model using a deliberately small keyword policy."""
    lowered = question.lower()
    unrelated_markers = (
        "weather",
        "sports score",
        "stock price",
        "write a poem",
        "recipe",
        "capital of",
    )
    if any(marker in lowered for marker in unrelated_markers):
        return (
            False,
            "The question does not appear to concern repository or code understanding.",
            [],
        )

    keyword_routes = (
        ("authentication", ("auth", "login", "permission", "session", "oauth")),
        ("architecture", ("architecture", "design", "structure", "component")),
        ("api", ("api", "endpoint", "route", "http")),
        ("dependencies", ("dependency", "dependencies", "package", "library")),
        ("documentation", ("documentation", "readme", "docs")),
    )
    selected = [
        identifier
        for identifier, keywords in keyword_routes
        if any(keyword in lowered for keyword in keywords)
    ]
    selected.append("code")
    return (
        True,
        "Automatic fallback routing was used; repository contents were not analyzed.",
        selected[:max_agents],
    )


def broad_overview_route(question: str, max_agents: int) -> list[str]:
    """Recognize valid high-level repository discovery questions."""
    lowered = " ".join(question.lower().split())
    repository_terms = ("repo", "repository", "codebase", "project")
    overview_terms = (
        "about",
        "contain",
        "purpose",
        "overview",
        "summary",
        "what kind",
        "what type",
        "web",
        "app",
        " ai ",
        "development",
    )
    padded = f" {lowered} "
    if any(term in lowered for term in repository_terms) and any(
        term in padded for term in overview_terms
    ):
        return ["architecture", "documentation", "code"][:max_agents]
    return []
