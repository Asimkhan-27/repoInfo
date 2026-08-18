"""Authoritative registry of repository-analysis specialists."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Specialist:
    """Stable specialist metadata used by routing and presentation."""

    identifier: str
    label: str
    description: str


SPECIALISTS = (
    Specialist(
        "architecture", "Architecture", "System structure, boundaries, and design patterns."
    ),
    Specialist(
        "authentication", "Authentication", "Identity, sessions, permissions, and access control."
    ),
    Specialist("api", "API", "HTTP interfaces, contracts, handlers, and integrations."),
    Specialist(
        "dependencies", "Dependencies", "Packages, versions, and external software dependencies."
    ),
    Specialist(
        "documentation", "Documentation", "Guides, comments, examples, and developer documentation."
    ),
    Specialist("code", "Code", "General source-code behavior and implementation details."),
)

SPECIALIST_BY_ID = {specialist.identifier: specialist for specialist in SPECIALISTS}
SPECIALIST_IDS = frozenset(SPECIALIST_BY_ID)
