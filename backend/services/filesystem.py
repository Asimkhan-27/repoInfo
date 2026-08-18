"""Windows-compatible removal for already-validated managed directory trees."""

import os
import shutil
import stat
from pathlib import Path


def remove_managed_tree(path: Path) -> None:
    """Remove a managed tree, retrying only Windows-style read-only entries."""

    def retry_readonly(function, value, error_info):
        error = error_info[1]
        if not isinstance(error, PermissionError):
            raise error
        os.chmod(value, stat.S_IWRITE)
        function(value)

    shutil.rmtree(path, onerror=retry_readonly)
