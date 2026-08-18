from contextlib import suppress
from pathlib import Path

from backend.indexing.discovery import FileDiscoveryService


def test_discovery_is_sorted_and_excludes_ignored_binary_large_and_symlink_files(tmp_path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "z.py").write_text("print('z')\n", encoding="utf-8")
    (tmp_path / "a.py").write_text("print('a')\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "hidden.py").write_text("hidden", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "dep.js").write_text("dep", encoding="utf-8")
    (tmp_path / "binary.py").write_bytes(b"a\x00b")
    (tmp_path / "large.py").write_text("x" * 101, encoding="utf-8")
    with suppress(OSError):
        (tmp_path / "linked.py").symlink_to(tmp_path / "a.py")

    files = FileDiscoveryService(max_file_bytes=100).discover(tmp_path)

    assert [file.relative_path for file in files] == ["a.py", "src/z.py"]


def test_utf8_bom_and_newlines_are_normalized(tmp_path) -> None:
    (tmp_path / "bom.py").write_bytes(b"\xef\xbb\xbfline1\r\nline2\r")

    [file] = FileDiscoveryService(100).discover(tmp_path)

    assert file.text == "line1\nline2\n"
    assert file.line_count == 2


def test_unreadable_file_is_skipped_safely(tmp_path, monkeypatch) -> None:
    good = tmp_path / "good.py"
    bad = tmp_path / "bad.py"
    good.write_text("pass", encoding="utf-8")
    bad.write_text("pass", encoding="utf-8")
    original = Path.read_bytes

    def guarded_read(path: Path):
        if path.name == "bad.py":
            raise OSError("private error")
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guarded_read)

    files = FileDiscoveryService(100).discover(tmp_path)

    assert [file.relative_path for file in files] == ["good.py"]
