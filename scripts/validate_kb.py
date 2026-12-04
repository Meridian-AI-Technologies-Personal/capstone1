"""Validate the knowledge base: front matter, structure, coverage, and gap integrity.

Usage:  python scripts/validate_kb.py
Exit code is non-zero if any check fails, so it can run in CI.
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "kb" / "raw"
GAPS = ROOT / "kb" / "gaps.yaml"

REQUIRED_KEYS = {"id", "title", "domain", "topic", "owner", "last_updated", "source"}
DOMAINS = {"IT", "HR", "Onboarding", "Payroll"}
MIN_DOCS = 30
MIN_QA = 100
MIN_PER_DOMAIN = 4

# Words that would signal real company names leaking in from source datasets.
LEAKED_NAMES = ["kreeda", "certainty infotech", "acme", "nova", "rahil"]


def split_front_matter(text: str) -> tuple[dict, str]:
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.DOTALL)
    if not match:
        raise ValueError("missing front matter")
    return yaml.safe_load(match.group(1)), match.group(2)


def main() -> int:
    errors: list[str] = []
    docs = sorted(RAW.rglob("*.md"))
    ids: set[str] = set()
    per_domain: Counter[str] = Counter()
    qa_total = 0
    corpus = ""

    for path in docs:
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        try:
            meta, body = split_front_matter(text)
        except ValueError as exc:
            errors.append(f"{rel}: {exc}")
            continue
        missing = REQUIRED_KEYS - set(meta)
        if missing:
            errors.append(f"{rel}: missing front matter keys {sorted(missing)}")
        if meta.get("domain") not in DOMAINS:
            errors.append(f"{rel}: domain {meta.get('domain')!r} not in {sorted(DOMAINS)}")
        if meta.get("id") in ids:
            errors.append(f"{rel}: duplicate id {meta.get('id')}")
        ids.add(meta.get("id"))
        per_domain[meta.get("domain")] += 1
        if not body.lstrip().startswith("# "):
            errors.append(f"{rel}: body must start with an H1 title")
        qa = len(re.findall(r"^### ", body, re.MULTILINE))
        if qa < 3:
            errors.append(f"{rel}: only {qa} FAQ entries (need at least 3)")
        qa_total += qa
        corpus += "\n" + text.lower()
        for name in LEAKED_NAMES:
            # Word-boundary match so "innovation" or "renovation" do not trigger "nova".
            if re.search(rf"\b{re.escape(name)}", text.lower()):
                errors.append(f"{rel}: leaked old or source-company name {name!r}")

    # Every email address in the KB must be on our own reserved domain.
    for path in docs:
        for address in re.findall(r"[\w.+-]+@[\w.-]+\.\w+", path.read_text(encoding="utf-8")):
            if not address.lower().endswith("@meridian.example.com"):
                errors.append(
                    f"{path.relative_to(ROOT).as_posix()}: foreign email address {address!r}"
                )

    # Gap integrity: forbidden terms must not appear anywhere in the KB.
    gaps = yaml.safe_load(GAPS.read_text(encoding="utf-8"))["gaps"]
    for gap in gaps:
        for term in gap["forbidden_terms"]:
            if term.lower() in corpus:
                errors.append(f"gap {gap['id']}: forbidden term {term!r} found in KB")

    if len(docs) < MIN_DOCS:
        errors.append(f"only {len(docs)} documents (need {MIN_DOCS}+)")
    if qa_total < MIN_QA:
        errors.append(f"only {qa_total} FAQ entries (need {MIN_QA}+)")
    for domain in DOMAINS:
        if per_domain[domain] < MIN_PER_DOMAIN:
            errors.append(f"domain {domain} has {per_domain[domain]} docs (need {MIN_PER_DOMAIN}+)")

    print(f"documents: {len(docs)}   FAQ entries: {qa_total}   gaps: {len(gaps)}")
    print("per domain:", dict(per_domain))
    if errors:
        print(f"\nFAILED with {len(errors)} problem(s):")
        for err in errors:
            print(" -", err)
        return 1
    print("OK: knowledge base is valid")
    return 0


if __name__ == "__main__":
    sys.exit(main())
