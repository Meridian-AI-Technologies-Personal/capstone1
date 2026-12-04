"""Chat with SmartDesk AI in the terminal. See app/ui/cli.py for options."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ui.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
