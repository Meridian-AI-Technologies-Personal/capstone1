"""Build only the BM25 keyword index (.bm25/bm25.json). Needs no key and no network.

Used when building the container image; `python -m scripts.build_kb` builds every index.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import get_settings  # noqa: E402
from app.rag.ingest import build_bm25_index, load_documents  # noqa: E402
from app.rag.retriever import bm25_file  # noqa: E402


def main() -> int:
    path = bm25_file(get_settings())
    print(f"BM25 index: {build_bm25_index(load_documents(), path)} chunks -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
