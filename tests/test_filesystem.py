import stat

from backend.services.filesystem import remove_managed_tree


def test_remove_managed_tree_handles_readonly_files(tmp_path):
    root = tmp_path / "managed"
    root.mkdir()
    readonly = root / "pack.idx"
    readonly.write_bytes(b"index")
    readonly.chmod(stat.S_IREAD)

    remove_managed_tree(root)

    assert not root.exists()
