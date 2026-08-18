from collections.abc import AsyncIterator
from uuid import uuid4

import httpx
import pytest

from backend.api.routes.repositories import (
    get_preparation_graph,
    get_repository_inspector,
    get_session_service,
)
from backend.main import create_app
from backend.services.git_repositories import ValidatedRepository
from backend.services.repositories import RepositoryInspector
from backend.services.repository_metadata import RepositoryMetadataStore
from backend.services.repository_storage import RepositoryStorage
from backend.services.sessions import SessionService

URL = "https://github.com/owner/repository"


class ValidGit:
    def validate(self, path):
        return ValidatedRepository("a" * 40, "main", 1, 4)


class FailedGraph:
    async def ainvoke(self, state):
        return {
            **state,
            "normalized_url": state["repo_url"],
            "success": False,
            "safe_error": "Action is not allowed for the current local state.",
            "existing_repository_id": 987654,
            "existing_commit_sha": "unrelated-secret-sha",
        }


@pytest.fixture
async def client(tmp_path) -> AsyncIterator[tuple[object, httpx.AsyncClient]]:
    app = create_app()
    storage = RepositoryStorage(tmp_path / "data")
    metadata = RepositoryMetadataStore(storage.metadata_root / "repoinfo.sqlite3")
    sessions = SessionService()
    inspector = RepositoryInspector(metadata, storage, ValidGit())
    app.dependency_overrides[get_repository_inspector] = lambda: inspector
    app.dependency_overrides[get_session_service] = lambda: sessions
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http_client:
        yield (app, storage, metadata), http_client


@pytest.mark.asyncio
async def test_inspect_new_and_existing_repository(client) -> None:
    (_, storage, metadata), http_client = client
    session_id = str(uuid4())
    payload = {"session_id": session_id, "repo_url": URL}

    new_response = await http_client.post("/api/v1/repositories/inspect", json=payload)

    assert new_response.status_code == 200
    assert new_response.json()["state"] == "not_cloned"
    assert new_response.json()["allowed_actions"] == ["clone"]

    key = storage.storage_key(URL)
    working_tree = storage.working_tree(key)
    working_tree.mkdir(parents=True)
    (working_tree / "main.py").write_text("pass", encoding="utf-8")
    metadata.upsert(
        URL,
        "owner",
        "repository",
        key,
        str(working_tree),
        "ready",
        "a" * 40,
        refreshed=True,
    )

    existing_response = await http_client.post("/api/v1/repositories/inspect", json=payload)

    assert existing_response.status_code == 200
    assert existing_response.json()["state"] == "ready_existing"
    assert existing_response.json()["allowed_actions"] == ["use_existing", "reclone"]


@pytest.mark.asyncio
async def test_prepare_returns_safe_conflict_and_validation_is_422(client) -> None:
    (app, _, _), http_client = client
    app.dependency_overrides[get_preparation_graph] = lambda: FailedGraph()

    conflict = await http_client.post(
        "/api/v1/repositories/prepare",
        json={"session_id": str(uuid4()), "repo_url": URL, "action": "use_existing"},
    )
    invalid = await http_client.post(
        "/api/v1/repositories/prepare",
        json={"session_id": "not-a-uuid", "repo_url": "file:///tmp/repo", "action": "clone"},
    )

    assert conflict.status_code == 409
    assert "not allowed" in conflict.json()["detail"]
    assert "987654" not in conflict.text
    assert "unrelated-secret-sha" not in conflict.text
    assert invalid.status_code == 422
    assert "Traceback" not in invalid.text
