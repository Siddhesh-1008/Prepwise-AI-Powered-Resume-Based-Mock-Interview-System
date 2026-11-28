"""Keep pytest's default temporary files in an account-owned system-temp namespace."""

import getpass
import os
import re
import subprocess
import tempfile
from pathlib import Path


def _account_name() -> str:
    """Use the security account, not USERNAME, which can be inherited by a sandbox."""
    try:
        name = os.getlogin()
    except OSError:
        try:
            name = subprocess.check_output(
                ["whoami"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            name = getpass.getuser()
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name) or "unknown"


def pytest_configure(config) -> None:
    # pytest's default root is %TEMP%\\pytest-of-<username>. In this workspace
    # that existing directory belongs to the sandbox account, not the Windows
    # user. Give each actual account its own new root while staying under TEMP.
    # An explicit --basetemp remains authoritative.
    if config.option.basetemp is None:
        user_temp_root = Path(tempfile.gettempdir()) / (
            "prepwise-pytest-" + _account_name()
        )
        user_temp_root.mkdir(parents=True, exist_ok=True)
        os.environ["PYTEST_DEBUG_TEMPROOT"] = str(user_temp_root)
