"""Bounded Git cloning and local repository validation."""

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from backend.repository_rules import ALLOWED_FILE_EXTENSIONS, IGNORED_DIRECTORY_NAMES


class RepositoryGitError(Exception):
    """Base safe repository operation error."""


class CloneFailedError(RepositoryGitError):
    pass


class CloneTimeoutError(RepositoryGitError):
    pass


class InvalidRepositoryError(RepositoryGitError):
    pass


class NoAnalyzableContentError(RepositoryGitError):
    pass


class RepositoryTooLargeError(RepositoryGitError):
    pass


class DirtyRepositoryError(RepositoryGitError):
    pass


@dataclass(frozen=True)
class ValidatedRepository:
    commit_sha: str
    default_branch: str | None
    file_count: int
    analyzable_bytes: int


class GitRepositoryService:
    """Clone public GitHub repositories without executing repository code."""

    def __init__(
        self,
        clone_timeout_seconds: float,
        max_files: int,
        max_total_bytes: int,
        max_file_bytes: int,
    ) -> None:
        self.clone_timeout_seconds = clone_timeout_seconds
        self.max_files = max_files
        self.max_total_bytes = max_total_bytes
        self.max_file_bytes = max_file_bytes

    def clone(self, canonical_url: str, destination: Path) -> None:
        """Create a shallow clone with prompts, LFS smudging, and hooks disabled."""
        environment = self._git_environment()
        command = [
            "git",
            "-c",
            f"core.hooksPath={os.devnull}",
            "-c",
            "credential.helper=",
            "-c",
            "http.followRedirects=initial",
            "-c",
            "submodule.recurse=false",
            "-c",
            "protocol.file.allow=never",
            "-c",
            "protocol.ssh.allow=never",
            "-c",
            "protocol.ext.allow=never",
            "-c",
            "protocol.git.allow=never",
            "clone",
            "--depth=1",
            "--single-branch",
            "--no-recurse-submodules",
            "--",
            canonical_url,
            str(destination),
        ]
        try:
            subprocess.run(
                command,
                check=True,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=self.clone_timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise CloneTimeoutError("Repository cloning timed out.") from exc
        except (OSError, subprocess.CalledProcessError) as exc:
            raise CloneFailedError("Repository cloning failed.") from exc

    def validate(self, working_tree: Path) -> ValidatedRepository:
        """Validate Git state and bounded analyzable file metadata without reading contents."""
        resolved_tree = working_tree.resolve()
        git_directory = resolved_tree / ".git"
        if not resolved_tree.is_dir() or not git_directory.is_dir() or git_directory.is_symlink():
            raise InvalidRepositoryError("Repository Git metadata or HEAD is invalid.")
        try:
            top_level = self._run_git(resolved_tree, "rev-parse", "--show-toplevel")
            if Path(os.fsdecode(top_level.stdout).strip()).resolve() != resolved_tree:
                raise InvalidRepositoryError("Repository working tree is invalid.")
            head = self._run_git(resolved_tree, "rev-parse", "--verify", "HEAD")
            commit_sha = os.fsdecode(head.stdout).strip().lower()
            if len(commit_sha) != 40 or any(char not in "0123456789abcdef" for char in commit_sha):
                raise InvalidRepositoryError("Repository Git metadata or HEAD is invalid.")

            branch = self._run_git(
                resolved_tree,
                "symbolic-ref",
                "--short",
                "-q",
                "HEAD",
                allowed_return_codes={0, 1},
            )
            default_branch = os.fsdecode(branch.stdout).strip() or None

            tracked = self._run_git(
                resolved_tree,
                "diff",
                "--name-only",
                "-z",
                "--no-ext-diff",
                "--no-textconv",
                "HEAD",
                "--",
            )
            untracked = self._run_git(
                resolved_tree,
                "ls-files",
                "--others",
                "--exclude-standard",
                "-z",
            )
            changed = {
                os.fsdecode(value)
                for value in tracked.stdout.split(b"\0") + untracked.stdout.split(b"\0")
                if value and self._is_analyzable_path(os.fsdecode(value))
            }
        except (OSError, subprocess.SubprocessError, UnicodeError, ValueError) as exc:
            raise InvalidRepositoryError("Repository Git metadata or HEAD is invalid.") from exc

        if changed:
            raise DirtyRepositoryError(
                "Repository has analyzable local changes. Reclone or prepare it again."
            )

        file_count = 0
        total_bytes = 0
        stack = [working_tree.resolve()]
        while stack:
            directory = stack.pop()
            try:
                entries = list(os.scandir(directory))
            except OSError as exc:
                raise InvalidRepositoryError("Repository files could not be inspected.") from exc
            for entry in entries:
                if entry.is_symlink():
                    continue
                if entry.is_dir(follow_symlinks=False):
                    if entry.name not in IGNORED_DIRECTORY_NAMES:
                        stack.append(Path(entry.path))
                    continue
                if not entry.is_file(follow_symlinks=False):
                    continue
                suffix = Path(entry.name).suffix.lower()
                if suffix not in ALLOWED_FILE_EXTENSIONS:
                    continue
                try:
                    size = entry.stat(follow_symlinks=False).st_size
                except OSError as exc:
                    raise InvalidRepositoryError(
                        "Repository files could not be inspected."
                    ) from exc
                if size > self.max_file_bytes:
                    continue
                file_count += 1
                total_bytes += size
                if file_count > self.max_files or total_bytes > self.max_total_bytes:
                    raise RepositoryTooLargeError("Repository exceeds configured analysis limits.")
        if file_count == 0:
            raise NoAnalyzableContentError(
                "Repository has no analyzable source or documentation files."
            )
        return ValidatedRepository(commit_sha, default_branch, file_count, total_bytes)

    def _run_git(
        self,
        working_tree: Path,
        *arguments: str,
        allowed_return_codes: set[int] | None = None,
    ) -> subprocess.CompletedProcess:
        command = [
            "git",
            "-C",
            str(working_tree),
            "-c",
            f"core.hooksPath={os.devnull}",
            "-c",
            "core.fsmonitor=false",
            "-c",
            "core.untrackedCache=false",
            "-c",
            "submodule.recurse=false",
            *arguments,
        ]
        result = subprocess.run(
            command,
            check=False,
            env=self._git_environment(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=min(self.clone_timeout_seconds, 30),
        )
        accepted = allowed_return_codes or {0}
        if result.returncode not in accepted:
            raise subprocess.CalledProcessError(result.returncode, command)
        return result

    @staticmethod
    def _git_environment() -> dict[str, str]:
        return {
            **os.environ,
            "GIT_TERMINAL_PROMPT": "0",
            "GCM_INTERACTIVE": "Never",
            "GIT_LFS_SKIP_SMUDGE": "1",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
        }

    @staticmethod
    def _is_analyzable_path(value: str) -> bool:
        normalized = value.replace("\\", "/")
        path = Path(normalized)
        if path.is_absolute() or ".." in path.parts:
            return False
        return path.suffix.lower() in ALLOWED_FILE_EXTENSIONS and not any(
            part in IGNORED_DIRECTORY_NAMES for part in path.parts[:-1]
        )
