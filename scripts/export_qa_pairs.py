"""Export every FAQ entry in kb/raw to kb/qa_pairs.json.

Format follows the capstone brief (section 3.2): {question, answer, category}, plus fields that
make the pairs traceable and usable as retrieval test data (id, doc_id, topic, origin).

The pairs are extracted from the documents, so they cannot drift from them. Re-run after
editing any document.

Usage:  python scripts/export_qa_pairs.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "kb" / "raw"
OUTPUT = ROOT / "kb" / "qa_pairs.json"


def parse(path: Path) -> tuple[dict, str]:
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", path.read_text(encoding="utf-8"), re.DOTALL)
    if not match:
        raise ValueError(f"{path}: missing front matter")
    return yaml.safe_load(match.group(1)), match.group(2)


def origin_of(meta: dict) -> str:
    return (
        "dataset-curated"
        if str(meta["source"]).startswith("hf:") and meta["id"] == "HR-13"
        else ("dataset-adapted" if "hf:" in str(meta["source"]) else "synthetic")
    )


def main() -> int:
    pairs: list[dict] = []
    for path in sorted(RAW.rglob("*.md")):
        meta, body = parse(path)
        counter = 0
        for question, answer in re.findall(
            r"^### (.+?)\n(.*?)(?=^#{1,3} |\Z)", body, re.DOTALL | re.MULTILINE
        ):
            answer = re.sub(r"\s+", " ", answer).strip()
            if not answer:
                continue
            counter += 1
            pairs.append(
                {
                    "id": f"{meta['id']}-Q{counter:02d}",
                    "question": question.strip(),
                    "answer": answer,
                    "category": meta["domain"],
                    "topic": meta["topic"],
                    "doc_id": meta["id"],
                    "origin": origin_of(meta),
                }
            )
    OUTPUT.write_text(json.dumps(pairs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    by_origin: dict[str, int] = {}
    for pair in pairs:
        by_origin[pair["origin"]] = by_origin.get(pair["origin"], 0) + 1
    print(f"wrote {len(pairs)} pairs to {OUTPUT.relative_to(ROOT)}  {by_origin}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
