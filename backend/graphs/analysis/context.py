"""Deterministic specialist-specific reranking of shared evidence."""

from backend.graphs.analysis.models import Evidence

DOMAIN_KEYWORDS = {
    "authentication": ("auth", "login", "token", "jwt", "session", "permission", "middleware"),
    "api": ("route", "controller", "endpoint", "request", "response", "schema", "api"),
    "dependencies": ("requirements", "pyproject", "package", "lock", "import", "dependency"),
    "documentation": ("readme", "docs", "documentation", ".md"),
    "architecture": ("main", "app", "service", "module", "config", "entry", "architecture"),
    "code": (),
}

DOCUMENT_SUFFIXES = (".md", ".rst", ".adoc", ".txt")
DEPENDENCY_FILES = (
    "pyproject.toml",
    "requirements.txt",
    "package.json",
    "package-lock.json",
    "poetry.lock",
    "cargo.toml",
    "go.mod",
)


def slice_contexts(
    selected: list[str],
    evidence: list[Evidence],
    max_chunks: int,
    max_characters: int,
) -> dict[str, list[Evidence]]:
    contexts: dict[str, list[Evidence]] = {}
    for agent_id in selected:
        keywords = DOMAIN_KEYWORDS[agent_id]

        def rank(
            item: Evidence,
            domain_keywords: tuple[str, ...] = keywords,
            specialist_id: str = agent_id,
        ) -> tuple[int, int, float, str, int, str]:
            haystack = " ".join(
                filter(
                    None,
                    (
                        item.relative_path,
                        item.symbol_name,
                        item.symbol_kind,
                        item.text[:1000],
                    ),
                )
            ).lower()
            matches = sum(keyword in haystack for keyword in domain_keywords)
            path = item.relative_path.lower()
            is_documentation = (
                path.endswith(DOCUMENT_SUFFIXES)
                or path.startswith("docs/")
                or "/docs/" in path
                or "readme" in path
            )
            if specialist_id == "documentation":
                category_priority = 0 if is_documentation else 1
            elif specialist_id == "dependencies":
                category_priority = 0 if path.rsplit("/", 1)[-1] in DEPENDENCY_FILES else 1
            else:
                category_priority = 1 if is_documentation else 0
            return (
                -matches,
                category_priority,
                item.distance,
                item.relative_path,
                item.start_line,
                item.chunk_id,
            )

        ranked = sorted(evidence, key=rank)
        chosen: list[Evidence] = []
        characters = 0
        for item in ranked:
            if len(chosen) >= max_chunks or characters + len(item.text) > max_characters:
                continue
            chosen.append(item)
            characters += len(item.text)
        contexts[agent_id] = chosen
    return contexts
