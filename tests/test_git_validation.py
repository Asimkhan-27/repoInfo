import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from git import Actor, Repo

from backend.services.git_repositories import (
    DirtyRepositoryError,
    GitRepositoryService,
    InvalidRepositoryError,
    NoAnalyzableContentError,
    RepositoryTooLargeError,
)
from backend.services.repository_storage import RepositoryStorage


def git_service(**overrides) -> GitRepositoryService:
    values = {
        "clone_timeout_seconds": 10,
        "max_files": 10,
        "max_total_bytes": 1_000,
        "max_file_bytes": 500,
    }
    values.update(overrides)
    return GitRepositoryService(**values)


def committed_repository(path: Path, filename: str, content: str) -> Path:
    path.mkdir()
    repo = Repo.init(path)
    (path / filename).write_text(content, encoding="utf-8")
    repo.index.add([filename])
    actor = Actor("RepoInfo Tests", "tests@example.invalid")
    repo.index.commit("initial", author=actor, committer=actor)
    repo.close()
    return path


def test_clone_is_bounded_single_branch_and_disables_execution_surfaces(
    tmp_path, monkeypatch
) -> None:
    observed = {}

    def fake_run(command, **kwargs):
        observed.update(command=command, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_run)

    git_service().clone("https://github.com/owner/repository", tmp_path / "clone")

    assert "--depth=1" in observed["command"]
    assert "--single-branch" in observed["command"]
    assert "--no-recurse-submodules" in observed["command"]
    assert "protocol.file.allow=never" in observed["command"]
    assert "protocol.ssh.allow=never" in observed["command"]
    assert observed["timeout"] == 10
    assert observed["stdin"] is subprocess.DEVNULL
    assert observed["env"]["GIT_TERMINAL_PROMPT"] == "0"
    assert observed["env"]["GIT_LFS_SKIP_SMUDGE"] == "1"
    assert observed["env"]["GIT_CONFIG_NOSYSTEM"] == "1"


def test_clone_timeout_and_failure_return_safe_errors(tmp_path, monkeypatch) -> None:
    service = git_service()

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("git", 10)

    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(Exception, match="timed out"):
        service.clone("https://github.com/owner/repository", tmp_path / "timeout")

    def failure(*args, **kwargs):
        raise subprocess.CalledProcessError(128, "git", stderr=b"sensitive")

    monkeypatch.setattr(subprocess, "run", failure)
    with pytest.raises(Exception, match="cloning failed") as caught:
        service.clone("https://github.com/owner/repository", tmp_path / "failed")
    assert "sensitive" not in str(caught.value)


def test_valid_repository_resolves_head_without_submodules(tmp_path) -> None:
    path = committed_repository(tmp_path / "repo", "main.py", "print('safe')")

    validated = git_service().validate(path)

    assert len(validated.commit_sha) == 40
    assert validated.file_count == 1
    assert not (path / ".git" / "modules").exists()


def test_validated_repository_can_be_promoted_without_open_git_handles() -> None:
    # Keep this Windows regression fixture below legacy MAX_PATH; pytest's nested
    # temporary root plus a 64-character storage key can exceed it.
    with TemporaryDirectory(prefix=".repoinfo-promote-", dir=Path.cwd()) as directory:
        root = Path(directory)
        storage = RepositoryStorage(root / "data")
        storage_key = "a" * 64
        path = committed_repository(root / "source", "main.py", "value = 1\n")
        staging = storage.create_staging_directory(storage_key)
        path = path.replace(staging / "working-tree")
        git_service().validate(path)
        promoted = storage.promote(path, storage_key)

        assert promoted.is_dir()
        assert (promoted / "main.py").is_file()


def test_repository_without_analyzable_content_is_rejected(tmp_path) -> None:
    path = committed_repository(tmp_path / "repo", "image.bin", "binary-ish")

    with pytest.raises(NoAnalyzableContentError):
        git_service().validate(path)


def test_repository_over_limits_is_rejected(tmp_path) -> None:
    path = committed_repository(tmp_path / "repo", "main.py", "x" * 20)

    with pytest.raises(RepositoryTooLargeError):
        git_service(max_total_bytes=10).validate(path)


def test_repository_with_invalid_head_is_rejected(tmp_path) -> None:
    path = tmp_path / "repo"
    path.mkdir()
    Repo.init(path)
    (path / "main.py").write_text("pass", encoding="utf-8")

    with pytest.raises(InvalidRepositoryError):
        git_service().validate(path)


@pytest.mark.parametrize("change", ["modified", "staged", "deleted", "untracked"])
def test_analyzable_working_tree_changes_are_rejected(tmp_path, change) -> None:
    path = committed_repository(tmp_path / "repo", "main.py", "value = 1\n")
    if change == "modified":
        (path / "main.py").write_text("value = 2\n", encoding="utf-8")
    elif change == "staged":
        (path / "main.py").write_text("value = 2\n", encoding="utf-8")
        Repo(path).index.add(["main.py"])
    elif change == "deleted":
        (path / "main.py").unlink()
    else:
        (path / "new.py").write_text("value = 2\n", encoding="utf-8")

    with pytest.raises(DirtyRepositoryError, match="Reclone or prepare"):
        git_service().validate(path)


def test_ignored_directory_and_irrelevant_file_changes_do_not_invalidate(tmp_path) -> None:
    path = committed_repository(tmp_path / "repo", "main.py", "value = 1\n")
    generated = path / "node_modules"
    generated.mkdir()
    (generated / "generated.py").write_text("value = 2\n", encoding="utf-8")
    (path / "notes.bin").write_bytes(b"irrelevant")

    validated = git_service().validate(path)

    assert validated.file_count == 1
