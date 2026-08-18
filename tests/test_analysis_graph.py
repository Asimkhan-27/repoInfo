import asyncio
import json
import sqlite3
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from backend.core.config import Settings
from backend.graphs.analysis import AnalysisServices, build_analysis_workflow
from backend.graphs.analysis.context import slice_contexts
from backend.graphs.analysis.models import Evidence
from backend.graphs.analysis.workflow import AnalysisWorkflow
from backend.indexing.models import RetrievalResult
from backend.schemas.planning import RoutingSource
from backend.services.answer_cache import AnswerCache, CacheSingleFlight
from backend.services.git_repositories import DirtyRepositoryError, ValidatedRepository
from backend.services.repository_metadata import RepositoryMetadataStore
from backend.services.repository_storage import RepositoryStorage
from backend.services.sessions import SessionService

URL = "https://github.com/owner/repository"
COMMIT = "a" * 40


class FakeGit:
    def validate(self, working_tree):
        return ValidatedRepository(COMMIT, "main", 1, 100)


class FakeIndexer:
    def __init__(self, results=None):
        self.results = results if results is not None else [result("chunk-auth", "auth.py", 1, 2)]
        self.retrieve_calls = []

    def inspect(self, repository, commit_sha):
        return SimpleNamespace(chunk_count=len(self.results), indexed_file_count=1)

    def retrieve(self, repository, question, k, fetch_k):
        self.retrieve_calls.append((repository.id, repository.commit_sha, question, k, fetch_k))
        return list(self.results)


class FakeRouter:
    def __init__(self, selected=None, accepted=True, failure=None):
        self.selected = selected or ["authentication", "code"]
        self.accepted = accepted
        self.calls = []
        self.failure = failure

    async def ainvoke(self, state):
        self.calls.append(state)
        if self.failure:
            raise self.failure
        return {
            "accepted": self.accepted,
            "reason": "Repository question." if self.accepted else "Unrelated question.",
            "selected_agents": self.selected if self.accepted else [],
            "routing_source": RoutingSource.FALLBACK,
        }


class FakeModel:
    def __init__(
        self,
        fail_agents=(),
        malformed_synthesis=False,
        repair_fails=False,
        specialist_source_ids=("S1",),
        synthesis_source_ids=("S1",),
        synthesis_answer="Authentication is implemented here [S1]",
        malformed_specialist=False,
    ):
        self.fail_agents = set(fail_agents)
        self.malformed_synthesis = malformed_synthesis
        self.repair_fails = repair_fails
        self.specialist_source_ids = list(specialist_source_ids)
        self.synthesis_source_ids = list(synthesis_source_ids)
        self.synthesis_answer = synthesis_answer
        self.malformed_specialist = malformed_specialist
        self.calls = []
        self.repair_calls = 0

    async def generate(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        if "repository specialist" in prompt:
            agent = next(
                item
                for item in ("Authentication", "Code", "API", "Architecture", "Documentation")
                if f"the {item} repository" in prompt
            ).lower()
            if agent in self.fail_agents:
                raise RuntimeError("private model failure")
            if self.malformed_specialist:
                self.malformed_specialist = False
                return "not-json"
            return json.dumps(
                {
                    "findings": [f"{agent} finding [S1]"],
                    "source_ids": self.specialist_source_ids,
                    "limitations": [],
                }
            )
        if "Repair the malformed repository-specialist response" in prompt:
            return json.dumps(
                {
                    "findings": ["repaired specialist finding [S1]"],
                    "source_ids": ["S1"],
                    "limitations": [],
                }
            )
        if "Repair the following malformed synthesis" in prompt:
            self.repair_calls += 1
            if self.repair_fails:
                return "still-not-json"
            return json.dumps(
                {
                    "answer": "Repaired grounded answer [S1]",
                    "source_ids": ["S1"],
                    "limitations": [],
                    "evidence_quality": "medium",
                }
            )
        if self.malformed_synthesis:
            return "not-json"
        return json.dumps(
            {
                "answer": self.synthesis_answer,
                "source_ids": self.synthesis_source_ids,
                "limitations": [],
                "evidence_quality": "high",
            }
        )


def result(chunk_id, path, start, end, text="def authenticate():\n    return True"):
    return RetrievalResult(
        chunk_id, text, path, "python", start, end, "authenticate", "function", None, 0.1
    )


def make_workflow(
    tmp_path,
    *,
    selected=None,
    accepted=True,
    results=None,
    model=None,
    settings=None,
    cache_enabled=False,
    cache_service=None,
    git=None,
):
    storage = RepositoryStorage(tmp_path / "data")
    metadata = RepositoryMetadataStore(storage.metadata_root / "repoinfo.sqlite3")
    sessions = SessionService()
    key = storage.storage_key(URL)
    working = storage.working_tree(key)
    working.mkdir(parents=True)
    (working / "auth.py").write_text("def authenticate():\n    return True\n", encoding="utf-8")
    (working / "api.py").write_text("def login():\n    return 401\n", encoding="utf-8")
    repository = metadata.upsert(
        URL, "owner", "repository", key, str(working), "ready", COMMIT, "main", refreshed=True
    )
    indexer = FakeIndexer(results)
    router = FakeRouter(selected, accepted)
    fake_model = model or FakeModel()
    config = settings or Settings(
        DATA_DIR=tmp_path / "data",
        SPECIALIST_MAX_CONCURRENCY=1,
        CONVERSATION_MAX_MESSAGES=6,
    )
    cache = cache_service or (
        AnswerCache(metadata.database_path, 100, None, 20) if cache_enabled else None
    )
    singleflight = CacheSingleFlight() if cache_enabled else None
    workflow = build_analysis_workflow(
        AnalysisServices(
            sessions,
            metadata,
            storage,
            git or FakeGit(),
            indexer,
            router,
            fake_model,
            config,
            cache,
            singleflight,
        )
    )
    return workflow, sessions, repository, indexer, router, fake_model


@pytest.mark.asyncio
async def test_bound_session_uses_one_retrieval_and_only_selected_specialists(tmp_path):
    workflow, sessions, repository, indexer, _, model = make_workflow(
        tmp_path, selected=["authentication"]
    )
    session_id = uuid4()
    sessions.ensure(session_id)
    sessions.bind(session_id, repository.id)

    answer = await workflow.ainvoke(session_id, "request-1", "How is authentication handled?")

    assert answer["status"] == "answered"
    assert answer["selected_specialists"] == ["authentication"]
    assert answer["completed_specialists"] == ["authentication"]
    assert len(indexer.retrieve_calls) == 1
    assert indexer.retrieve_calls[0][:2] == (repository.id, COMMIT)
    specialist_prompts = [prompt for prompt, _ in model.calls if "repository specialist" in prompt]
    assert len(specialist_prompts) == 1
    assert answer["citations"][0]["relative_path"] == "auth.py"


@pytest.mark.asyncio
async def test_malformed_specialist_output_is_repaired_once(tmp_path):
    model = FakeModel(malformed_specialist=True)
    workflow, sessions, repository, _, _, _ = make_workflow(
        tmp_path, selected=["code"], model=model
    )
    session_id = uuid4()
    sessions.ensure(session_id)
    sessions.bind(session_id, repository.id)

    answer = await workflow.ainvoke(session_id, "specialist-repair", "What is this code?")

    assert answer["status"] == "answered"
    assert answer["completed_specialists"] == ["code"]
    assert (
        sum(
            "Repair the malformed repository-specialist response" in prompt
            for prompt, _ in model.calls
        )
        == 1
    )


@pytest.mark.asyncio
async def test_repeated_history_and_separate_sessions_are_isolated(tmp_path):
    workflow, sessions, repository, _, router, model = make_workflow(tmp_path)
    first_session, second_session = uuid4(), uuid4()
    for session_id in (first_session, second_session):
        sessions.ensure(session_id)
        sessions.bind(session_id, repository.id)

    await workflow.ainvoke(first_session, "one", "First authentication question?")
    await workflow.ainvoke(first_session, "two", "Follow-up question?")
    await workflow.ainvoke(second_session, "three", "Independent question?")

    second_turn = next(prompt for prompt, _ in model.calls if "Follow-up question?" in prompt)
    independent = next(prompt for prompt, _ in model.calls if "Independent question?" in prompt)
    assert "First authentication question?" in second_turn
    assert "First authentication question?" not in independent
    assert "First authentication question?" in router.calls[1]["conversation_context"]
    assert "First authentication question?" not in router.calls[2]["conversation_context"]
    assert router.calls[1]["question"] == "Follow-up question?"
    assert "Follow-up question?" not in router.calls[1]["conversation_context"]

    await workflow.clear(first_session)
    await workflow.ainvoke(first_session, "four", "After clear?")
    after_clear = next(prompt for prompt, _ in model.calls if "After clear?" in prompt)
    assert "First authentication question?" not in after_clear


@pytest.mark.asyncio
async def test_rejection_skips_retrieval_and_specialists(tmp_path):
    workflow, sessions, repository, indexer, _, model = make_workflow(tmp_path, accepted=False)
    session_id = uuid4()
    sessions.ensure(session_id)
    sessions.bind(session_id, repository.id)

    answer = await workflow.ainvoke(session_id, "reject", "Write a poem")

    assert answer["status"] == "rejected"
    assert indexer.retrieve_calls == []
    assert model.calls == []


@pytest.mark.asyncio
async def test_router_exception_is_failed_not_rejected_and_skips_downstream(tmp_path):
    workflow, sessions, repository, indexer, router, model = make_workflow(tmp_path)
    router.failure = RuntimeError("private routing failure")
    session_id = uuid4()
    sessions.ensure(session_id)
    sessions.bind(session_id, repository.id)

    answer = await workflow.ainvoke(session_id, "route-fail", "How does auth work?")

    assert answer["status"] == "failed"
    assert answer["error_code"] == "routing_failed"
    assert answer["answer"] == "The question could not be routed safely."
    assert indexer.retrieve_calls == []
    assert model.calls == []


@pytest.mark.asyncio
async def test_one_specialist_failure_produces_partial_and_all_failure_is_safe(tmp_path):
    partial_model = FakeModel(fail_agents={"authentication"})
    workflow, sessions, repository, _, _, _ = make_workflow(
        tmp_path / "partial", model=partial_model
    )
    session_id = uuid4()
    sessions.ensure(session_id)
    sessions.bind(session_id, repository.id)
    partial = await workflow.ainvoke(session_id, "partial", "How does auth work?")

    assert partial["status"] == "partial"
    assert partial["completed_specialists"] == ["code"]
    assert partial["failed_specialists"] == ["authentication"]

    failed_model = FakeModel(fail_agents={"authentication", "code"})
    failed_flow, failed_sessions, failed_repo, _, _, _ = make_workflow(
        tmp_path / "failed", model=failed_model
    )
    failed_session = uuid4()
    failed_sessions.ensure(failed_session)
    failed_sessions.bind(failed_session, failed_repo.id)
    failed = await failed_flow.ainvoke(failed_session, "failed", "How does auth work?")
    assert failed["status"] == "failed"
    assert "failed safely" in failed["answer"].lower()


@pytest.mark.asyncio
async def test_synthesis_cannot_use_retrieved_but_specialist_unsupported_source(tmp_path):
    retrieved = [
        result("auth", "auth.py", 1, 2),
        result("api", "api.py", 1, 2, "def login():\n    return 401"),
    ]
    model = FakeModel(synthesis_source_ids=("S2",), synthesis_answer="Returns 401 [S2]")
    workflow, sessions, repository, _, _, _ = make_workflow(
        tmp_path, selected=["authentication"], results=retrieved, model=model
    )
    session_id = uuid4()
    sessions.ensure(session_id)
    sessions.bind(session_id, repository.id)

    answer = await workflow.ainvoke(session_id, "unsupported", "What happens?")

    assert answer["status"] == "partial"
    assert answer["citations"] == []
    assert "[S2]" not in answer["answer"]


@pytest.mark.asyncio
async def test_successful_findings_without_supported_sources_skip_synthesis(tmp_path):
    model = FakeModel(specialist_source_ids=())
    workflow, sessions, repository, _, _, _ = make_workflow(tmp_path, model=model)
    session_id = uuid4()
    sessions.ensure(session_id)
    sessions.bind(session_id, repository.id)

    answer = await workflow.ainvoke(session_id, "ungrounded", "How does auth work?")

    assert answer["status"] == "partial"
    assert answer["citations"] == []
    assert "no retrieved sources" in answer["answer"].lower()
    synthesis_calls = [prompt for prompt, _ in model.calls if "Synthesize a direct" in prompt]
    assert synthesis_calls == []


@pytest.mark.asyncio
async def test_empty_and_duplicate_retrieval_and_synthesis_repair(tmp_path):
    empty_flow, sessions, repository, indexer, _, _ = make_workflow(tmp_path / "empty", results=[])
    session_id = uuid4()
    sessions.ensure(session_id)
    sessions.bind(session_id, repository.id)
    empty = await empty_flow.ainvoke(session_id, "empty", "Where is auth?")
    assert empty["status"] == "partial"
    assert empty["retrieval_count"] == 0
    assert len(indexer.retrieve_calls) == 1

    duplicate = result("same", "auth.py", 1, 2)
    model = FakeModel(malformed_synthesis=True)
    flow, sessions2, repository2, _, _, _ = make_workflow(
        tmp_path / "repair", results=[duplicate, duplicate], model=model
    )
    second = uuid4()
    sessions2.ensure(second)
    sessions2.bind(second, repository2.id)
    repaired = await flow.ainvoke(second, "repair", "Where is auth?")
    assert repaired["retrieval_count"] == 1
    assert repaired["answer"] == "Repaired grounded answer [S1]"
    assert model.repair_calls == 1


@pytest.mark.asyncio
async def test_failed_synthesis_repair_uses_one_deterministic_partial(tmp_path):
    model = FakeModel(malformed_synthesis=True, repair_fails=True)
    workflow, sessions, repository, _, _, _ = make_workflow(tmp_path, model=model)
    session_id = uuid4()
    sessions.ensure(session_id)
    sessions.bind(session_id, repository.id)

    answer = await workflow.ainvoke(session_id, "fallback", "How does auth work?")

    assert answer["status"] == "partial"
    assert "finding" in answer["answer"]
    assert model.repair_calls == 1


@pytest.mark.asyncio
async def test_specialist_timeout_keeps_successful_sibling(tmp_path):
    class SlowAuthenticationModel(FakeModel):
        async def generate(self, prompt, **kwargs):
            if "the Authentication repository" in prompt:
                await asyncio.sleep(0.05)
            return await super().generate(prompt, **kwargs)

    settings = Settings(
        DATA_DIR=tmp_path / "data",
        SPECIALIST_TIMEOUT_SECONDS=0.01,
        SPECIALIST_MAX_CONCURRENCY=1,
    )
    workflow, sessions, repository, _, _, _ = make_workflow(
        tmp_path, model=SlowAuthenticationModel(), settings=settings
    )
    session_id = uuid4()
    sessions.ensure(session_id)
    sessions.bind(session_id, repository.id)

    answer = await workflow.ainvoke(session_id, "timeout", "How does auth work?")

    assert answer["status"] == "partial"
    assert answer["completed_specialists"] == ["code"]
    assert answer["failed_specialists"] == ["authentication"]


def test_context_prioritization_fallback_and_caps():
    evidence = [
        Evidence("S1", "1", 1, COMMIT, "misc.py", "python", 1, 1, None, None, "general", 0.01),
        Evidence(
            "S2", "2", 1, COMMIT, "auth/login.py", "python", 1, 1, "login", "function", "token", 0.2
        ),
        Evidence("S3", "3", 1, COMMIT, "README.md", "markdown", 1, 1, None, None, "docs", 0.1),
    ]
    contexts = slice_contexts(["authentication", "documentation", "code"], evidence, 1, 100)
    assert contexts["authentication"][0].source_id == "S2"
    assert contexts["documentation"][0].source_id == "S3"
    assert contexts["code"][0].source_id == "S1"
    assert all(len(items) == 1 for items in contexts.values())


def test_implementation_domains_prefer_code_while_documentation_prefers_readme():
    code = Evidence(
        "S1",
        "code",
        1,
        COMMIT,
        "auth.py",
        "python",
        1,
        2,
        "authenticate",
        "function",
        "def authenticate(token): return validate(token)",
        0.2,
    )
    readme = Evidence(
        "S2",
        "docs",
        1,
        COMMIT,
        "README.md",
        "markdown",
        1,
        2,
        None,
        None,
        "Authentication validates a token.",
        0.01,
    )
    contexts = slice_contexts(["authentication", "api", "documentation"], [readme, code], 1, 500)
    assert contexts["authentication"] == [code]
    assert contexts["documentation"] == [readme]
    assert contexts["api"] == [code]


@pytest.mark.asyncio
async def test_unknown_and_unbound_sessions_fail_without_retrieval(tmp_path):
    workflow, sessions, _, indexer, _, _ = make_workflow(tmp_path)
    unknown = await workflow.ainvoke(uuid4(), "unknown", "Question?")
    unbound_id = uuid4()
    sessions.ensure(unbound_id)
    unbound = await workflow.ainvoke(unbound_id, "unbound", "Question?")
    assert unknown["error_code"] == "unknown_session"
    assert unbound["error_code"] == "unbound_session"
    assert indexer.retrieve_calls == []


@pytest.mark.asyncio
async def test_history_is_truncated_to_configured_message_count(tmp_path):
    settings = Settings(
        DATA_DIR=tmp_path / "data",
        CONVERSATION_MAX_MESSAGES=2,
        CONVERSATION_MAX_CHARACTERS=10_000,
    )
    workflow, sessions, repository, _, _, model = make_workflow(tmp_path, settings=settings)
    session_id = uuid4()
    sessions.ensure(session_id)
    sessions.bind(session_id, repository.id)
    await workflow.ainvoke(session_id, "one", "Old question?")
    await workflow.ainvoke(session_id, "two", "Recent question?")
    await workflow.ainvoke(session_id, "three", "Current question?")
    current = next(prompt for prompt, _ in model.calls if "Current question?" in prompt)
    assert "Recent question?" in current
    assert "Old question?" not in current


@pytest.mark.asyncio
async def test_same_session_requests_serialize_and_preserve_arrival_order(tmp_path):
    class SlowModel(FakeModel):
        async def generate(self, prompt, **kwargs):
            await asyncio.sleep(0.01)
            return await super().generate(prompt, **kwargs)

    workflow, sessions, repository, _, router, _ = make_workflow(tmp_path, model=SlowModel())
    session_id = uuid4()
    sessions.ensure(session_id)
    sessions.bind(session_id, repository.id)
    first = asyncio.create_task(workflow.ainvoke(session_id, "first", "First question?"))
    await asyncio.sleep(0)
    second = asyncio.create_task(workflow.ainvoke(session_id, "second", "What does it return?"))
    await asyncio.gather(first, second)

    assert [call["question"] for call in router.calls] == [
        "First question?",
        "What does it return?",
    ]
    assert "First question?" in router.calls[1]["conversation_context"]


@pytest.mark.asyncio
async def test_different_sessions_are_not_globally_locked_and_clear_removes_tracking():
    class ConcurrentGraph:
        def __init__(self):
            self.active = 0
            self.maximum = 0

        async def ainvoke(self, state, **kwargs):
            self.active += 1
            self.maximum = max(self.maximum, self.active)
            await asyncio.sleep(0.03)
            self.active -= 1
            return state

    graph = ConcurrentGraph()
    saver = InMemorySaver()
    workflow = AnalysisWorkflow(graph, saver, 10)
    first, second = uuid4(), uuid4()
    await asyncio.gather(
        workflow.ainvoke(first, "one", "One?"),
        workflow.ainvoke(second, "two", "Two?"),
    )
    assert graph.maximum == 2
    assert str(first) in workflow._session_locks
    await workflow.clear(first)
    assert str(first) not in workflow._session_locks
    assert str(first) not in workflow._threads


@pytest.mark.asyncio
async def test_valid_cache_hit_skips_expensive_stages_and_appends_history(tmp_path):
    workflow, sessions, repository, indexer, router, model = make_workflow(
        tmp_path, selected=["authentication"], cache_enabled=True
    )
    first, second = uuid4(), uuid4()
    for session_id in (first, second):
        sessions.ensure(session_id)
        sessions.bind(session_id, repository.id)
    initial = await workflow.ainvoke(first, "miss", "How is authentication implemented?")
    calls = (len(router.calls), len(indexer.retrieve_calls), len(model.calls))
    cached = await workflow.ainvoke(second, "hit", "  How   is authentication implemented?  ")

    assert initial["cache_hit"] is False
    assert cached["cache_hit"] is True
    assert (len(router.calls), len(indexer.retrieve_calls), len(model.calls)) == calls
    await workflow.ainvoke(second, "follow", "What does it return?")
    assert any(initial["answer"] in call["conversation_context"] for call in router.calls)


@pytest.mark.asyncio
async def test_dirty_working_tree_rejects_before_serving_cache_hit(tmp_path):
    class ToggleGit(FakeGit):
        dirty = False

        def validate(self, working_tree):
            if self.dirty:
                raise DirtyRepositoryError("Repository has analyzable local changes.")
            return super().validate(working_tree)

    git = ToggleGit()
    workflow, sessions, repository, indexer, router, _ = make_workflow(
        tmp_path,
        selected=["authentication"],
        cache_enabled=True,
        git=git,
    )
    first, second = uuid4(), uuid4()
    for session_id in (first, second):
        sessions.ensure(session_id)
        sessions.bind(session_id, repository.id)
    await workflow.ainvoke(first, "miss", "How does auth work?")
    calls = (len(indexer.retrieve_calls), len(router.calls))
    git.dirty = True

    result = await workflow.ainvoke(second, "dirty", "How does auth work?")

    assert result["status"] == "failed"
    assert result["error_code"] == "dirty_repository"
    assert "Reclone or prepare" in result["answer"]
    assert (len(indexer.retrieve_calls), len(router.calls)) == calls


@pytest.mark.asyncio
async def test_stale_cache_entry_revalidates_and_runs_full_analysis(tmp_path):
    workflow, sessions, repository, indexer, router, _ = make_workflow(
        tmp_path, selected=["authentication"], cache_enabled=True
    )
    first, second = uuid4(), uuid4()
    for session_id in (first, second):
        sessions.ensure(session_id)
        sessions.bind(session_id, repository.id)
    await workflow.ainvoke(first, "miss", "How does auth work?")
    working = workflow.graph  # keep the compiled workflow alive while mutating its fixture
    del working
    repository_path = tmp_path / "data" / "repositories" / repository.storage_key / "working-tree"
    (repository_path / "auth.py").write_text(
        "def authenticate():\n    return False\n", encoding="utf-8"
    )
    retrievals = len(indexer.retrieve_calls)
    routes = len(router.calls)
    result = await workflow.ainvoke(second, "stale", "How does auth work?")
    assert result["cache_hit"] is False
    assert len(indexer.retrieve_calls) == retrievals + 1
    assert len(router.calls) == routes + 1


@pytest.mark.parametrize("corruption", ["missing_file", "wrong_commit", "unsupported_source"])
@pytest.mark.asyncio
async def test_invalid_cached_evidence_is_stale_and_runs_full_analysis(tmp_path, corruption):
    workflow, sessions, repository, indexer, router, _ = make_workflow(
        tmp_path, selected=["authentication"], cache_enabled=True
    )
    first, second = uuid4(), uuid4()
    for session_id in (first, second):
        sessions.ensure(session_id)
        sessions.bind(session_id, repository.id)
    await workflow.ainvoke(first, "miss", "How does auth work?")
    database = tmp_path / "data" / "metadata" / "repoinfo.sqlite3"
    with sqlite3.connect(database) as connection:
        public_json, evidence_json = connection.execute(
            "SELECT public_response_json, evidence_snapshot_json FROM answer_cache"
        ).fetchone()
        public = json.loads(public_json)
        evidence = json.loads(evidence_json)
        if corruption == "missing_file":
            evidence[0]["relative_path"] = "missing.py"
        elif corruption == "wrong_commit":
            evidence[0]["commit_sha"] = "b" * 40
        else:
            public["citations"][0]["source_id"] = "S999"
        connection.execute(
            "UPDATE answer_cache SET public_response_json = ?, evidence_snapshot_json = ?",
            (json.dumps(public), json.dumps(evidence)),
        )
    retrievals = len(indexer.retrieve_calls)
    routes = len(router.calls)
    result = await workflow.ainvoke(second, f"stale-{corruption}", "How does auth work?")
    assert result["cache_hit"] is False
    assert len(indexer.retrieve_calls) == retrievals + 1
    assert len(router.calls) == routes + 1


@pytest.mark.asyncio
async def test_grounded_partial_is_cached_but_rejected_is_not(tmp_path):
    model = FakeModel(fail_agents={"authentication"})
    workflow, sessions, repository, indexer, router, _ = make_workflow(
        tmp_path / "partial", model=model, cache_enabled=True
    )
    first, second = uuid4(), uuid4()
    for session_id in (first, second):
        sessions.ensure(session_id)
        sessions.bind(session_id, repository.id)
    partial = await workflow.ainvoke(first, "partial-miss", "How does auth work?")
    cached = await workflow.ainvoke(second, "partial-hit", "How does auth work?")
    assert partial["status"] == "partial" and partial["citations"]
    assert cached["cache_hit"] is True

    rejected_flow, rejected_sessions, rejected_repo, rejected_indexer, rejected_router, _ = (
        make_workflow(tmp_path / "rejected", accepted=False, cache_enabled=True)
    )
    for session_id in (first, second):
        rejected_sessions.ensure(session_id)
        rejected_sessions.bind(session_id, rejected_repo.id)
    await rejected_flow.ainvoke(first, "reject-one", "Write a poem")
    await rejected_flow.ainvoke(second, "reject-two", "Write a poem")
    assert len(rejected_router.calls) == 2
    assert rejected_indexer.retrieve_calls == []


@pytest.mark.asyncio
async def test_cache_singleflight_coalesces_same_key_and_cleans_lock(tmp_path):
    class SlowModel(FakeModel):
        async def generate(self, prompt, **kwargs):
            await asyncio.sleep(0.02)
            return await super().generate(prompt, **kwargs)

    workflow, sessions, repository, indexer, router, model = make_workflow(
        tmp_path,
        selected=["authentication"],
        model=SlowModel(),
        cache_enabled=True,
    )
    first, second = uuid4(), uuid4()
    for session_id in (first, second):
        sessions.ensure(session_id)
        sessions.bind(session_id, repository.id)
    results = await asyncio.gather(
        workflow.ainvoke(first, "leader", "How does auth work?"),
        workflow.ainvoke(second, "waiter", "How does auth work?"),
    )
    assert sorted(item["cache_hit"] for item in results) == [False, True]
    assert len(indexer.retrieve_calls) == 1
    assert len(router.calls) == 1
    assert len(model.calls) == 2
    assert workflow.singleflight.tracked_keys == 0


@pytest.mark.asyncio
async def test_cache_read_and_write_failures_degrade_to_uncached_analysis(tmp_path):
    class ReadFailure:
        def get(self, key):
            raise RuntimeError("private read failure")

    read_flow, sessions, repository, indexer, _, _ = make_workflow(
        tmp_path / "read", cache_enabled=True, cache_service=ReadFailure()
    )
    session_id = uuid4()
    sessions.ensure(session_id)
    sessions.bind(session_id, repository.id)
    read_result = await read_flow.ainvoke(session_id, "read", "How does auth work?")
    assert read_result["status"] == "answered"
    assert len(indexer.retrieve_calls) == 1

    class WriteFailure:
        def get(self, key):
            return None

        def put(self, *args):
            raise RuntimeError("private write failure")

    write_flow, sessions2, repository2, _, _, _ = make_workflow(
        tmp_path / "write", cache_enabled=True, cache_service=WriteFailure()
    )
    second = uuid4()
    sessions2.ensure(second)
    sessions2.bind(second, repository2.id)
    write_result = await write_flow.ainvoke(second, "write", "How does auth work?")
    assert write_result["status"] == "answered"
    assert write_result["cache_status"] == "write_failed"
    assert "Answer cache write failed safely." in write_result["notices"]
