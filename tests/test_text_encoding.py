from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".md", ".toml", ".ps1", ".example"}
TEXT_NAMES = {".gitignore"}
EXCLUDED_ROOTS = {".venv", "data", ".pytest_cache", ".ruff_cache"}


def test_project_text_files_are_utf8_without_common_mojibake():
    forbidden = (
        "\u00e2\u20ac\u201d",
        "\u00e2\u20ac\u201c",
        "\u00e2\u20ac\u0153",
        "\u00e2\u20ac\u009d",
        "\u00e2\u20ac\u2122",
        "\u00f0\u0178",
        "\u00ef\u00bf\u00bd",
        "\ufffd",
    )
    checked = 0
    for path in PROJECT_ROOT.rglob("*"):
        relative = path.relative_to(PROJECT_ROOT)
        if not path.is_file() or relative.parts[0] in EXCLUDED_ROOTS:
            continue
        if path.suffix not in TEXT_SUFFIXES and path.name not in TEXT_NAMES:
            continue
        text = path.read_bytes().decode("utf-8", errors="strict")
        assert not any(marker in text for marker in forbidden), relative.as_posix()
        checked += 1
    assert checked >= 80
