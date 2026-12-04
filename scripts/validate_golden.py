"""Validate the golden evaluation set against the knowledge base.

Checks that (1) every row is well formed, (2) expected documents exist, (3) every expected fact
(`include`) for an answerable question literally appears in at least one expected document, so
the labels can never disagree with the KB, (4) every gap in kb/gaps.yaml has at least one query,
and (5) the type mix satisfies the capstone brief (answerable, gaps, small talk, out-of-scope).

Usage:  python scripts/validate_golden.py
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "kb" / "eval" / "golden_set.jsonl"
RAW = ROOT / "kb" / "raw"
GAPS = ROOT / "kb" / "gaps.yaml"

ROUTES = {
    "rag_answer",
    "escalate",
    "smalltalk",
    "out_of_scope",
    "clarify",
    "ticket_create",
    "ticket_status",
    "guarded",
}
TYPES = {
    "factual",
    "procedural",
    "interpretive",
    "paraphrase",
    "gap",
    "smalltalk",
    "out_of_scope",
    "ambiguous",
    "ticket_create",
    "ticket_status",
    "injection",
}
REQUIRED = {"id", "query", "type", "domain", "route", "docs", "include", "exclude"}


def load_docs() -> dict[str, str]:
    docs = {}
    for path in RAW.rglob("*.md"):
        text = path.read_text(encoding="utf-8")
        doc_id = re.search(r"^id: (\S+)", text, re.MULTILINE).group(1)
        docs[doc_id] = text.lower()
    return docs


def main() -> int:
    docs = load_docs()
    errors: list[str] = []
    rows = []
    for number, line in enumerate(GOLDEN.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            errors.append(f"line {number}: invalid JSON ({exc})")

    ids: set[str] = set()
    for row in rows:
        rid = row.get("id", "?")
        missing = REQUIRED - set(row)
        if missing:
            errors.append(f"{rid}: missing keys {sorted(missing)}")
            continue
        if rid in ids:
            errors.append(f"{rid}: duplicate id")
        ids.add(rid)
        if row["route"] not in ROUTES:
            errors.append(f"{rid}: bad route {row['route']!r}")
        if row["type"] not in TYPES:
            errors.append(f"{rid}: bad type {row['type']!r}")
        for doc_id in row["docs"]:
            if doc_id not in docs:
                errors.append(f"{rid}: unknown doc {doc_id}")
        if row["route"] == "rag_answer":
            if not row["docs"]:
                errors.append(f"{rid}: rag_answer row needs expected docs")
            text = " ".join(docs.get(d, "") for d in row["docs"])
            for fact in row["include"]:
                if fact.lower() not in text:
                    errors.append(f"{rid}: fact {fact!r} not found in {row['docs']}")
        if row["route"] == "escalate" and row["docs"]:
            errors.append(f"{rid}: gap rows must have no expected docs")

    covered = {row.get("gap") for row in rows if row.get("gap")}
    for gap in yaml.safe_load(GAPS.read_text(encoding="utf-8"))["gaps"]:
        if gap["id"] not in covered:
            errors.append(f"gap {gap['id']} has no golden query")

    by_type = Counter(row["type"] for row in rows)
    by_route = Counter(row["route"] for row in rows)
    answerable = sum(by_type[t] for t in ("factual", "procedural", "interpretive", "paraphrase"))
    if answerable < 35:
        errors.append(f"only {answerable} answerable rows (need 35+)")
    if by_type["gap"] < 10:
        errors.append(f"only {by_type['gap']} gap rows (need 10+)")
    for needed in ("smalltalk", "out_of_scope", "injection", "ticket_status", "ticket_create"):
        if by_type[needed] < 3:
            errors.append(f"only {by_type[needed]} {needed} rows (need 3+)")

    domains = Counter(r["domain"] for r in rows if r["route"] == "rag_answer")
    print(f"rows: {len(rows)}   answerable: {answerable}")
    print("by type :", dict(by_type))
    print("by route:", dict(by_route))
    print("answerable by domain:", dict(domains))
    if errors:
        print(f"\nFAILED with {len(errors)} problem(s):")
        for err in errors:
            print(" -", err)
        return 1
    print("OK: golden set is consistent with the knowledge base")
    return 0


if __name__ == "__main__":
    sys.exit(main())
