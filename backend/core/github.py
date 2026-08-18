"""Validation and normalization for supported GitHub repository URLs."""

from urllib.parse import urlsplit, urlunsplit


def normalize_github_url(value: str) -> str:
    """Return a canonical public HTTPS GitHub repository URL."""
    raw = value.strip()
    parsed = urlsplit(raw)
    if parsed.scheme != "https":
        raise ValueError("Repository URL must use HTTPS.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Repository URL must not contain credentials.")
    if parsed.hostname is None or parsed.hostname.lower() != "github.com":
        raise ValueError("Repository URL must use github.com.")
    if parsed.port is not None:
        raise ValueError("Repository URL must not specify a port.")
    if parsed.query or parsed.fragment:
        raise ValueError("Repository URL must not contain a query or fragment.")
    segments = [segment for segment in parsed.path.split("/") if segment]
    if len(segments) != 2:
        raise ValueError("Repository URL must contain exactly an owner and repository.")
    owner, repository = segments
    if repository.endswith(".git"):
        repository = repository[:-4]
    if not owner or not repository or owner in {".", ".."} or repository in {".", ".."}:
        raise ValueError("Repository URL must contain a valid owner and repository.")
    return urlunsplit(("https", "github.com", f"/{owner}/{repository}", "", ""))
