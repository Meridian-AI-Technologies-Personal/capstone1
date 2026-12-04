"""Keep Chainlit away from our DATABASE_URL.

Chainlit treats an environment variable named DATABASE_URL as the address of its own storage database,
and then fails (it needs another database driver and its own tables). Our setting has the same name, so
when it was set the web page loaded blank. The guard reads our settings first, while the variable is
still visible, and then removes it from this process so only our code uses it.
"""

from __future__ import annotations

import os
from collections.abc import Callable, MutableMapping


def keep_chainlit_off_our_database(
    environ: MutableMapping[str, str] | None = None,
    read_settings: Callable[[], object] | None = None,
) -> bool:
    """Returns True if DATABASE_URL was present and has been hidden from Chainlit."""
    if read_settings is None:
        from app.core.config import get_settings as read_settings
    environ = os.environ if environ is None else environ
    read_settings()  # our own copy is cached here, before the variable disappears
    return environ.pop("DATABASE_URL", None) is not None
