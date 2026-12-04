"""Download the public source datasets used as seeds for the knowledge base (Option C).

Sources
  Hugging Face (rows API, no login):
    strova-ai/hr-policies-qa-dataset, EmbraceCoder/HR_Policy,
    Console-AI/IT-helpdesk-synthetic-tickets
  Kaggle (public download endpoint):
    adisongoh/it-service-ticket-classification-dataset,
    suraj520/customer-support-ticket-dataset

Output goes to kb/source/ (git-ignored). Re-run to reproduce. Check each dataset's licence
on its page before redistributing any of it.

Usage:  python scripts/fetch_datasets.py [--skip-kaggle]
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "kb" / "source"
HF_ROWS = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset={name}&config=default&split=train&offset={offset}&length=100"
)
KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/{slug}"

HF_DATASETS = {
    # Full row counts as reported by the datasets-server (verified 2026-11-25).
    "strova-ai/hr-policies-qa-dataset": 644,
    "EmbraceCoder/HR_Policy": 123,
    "Console-AI/IT-helpdesk-synthetic-tickets": 500,
}
KAGGLE_DATASETS = {
    "adisongoh/it-service-ticket-classification-dataset": "kaggle_it_service_tickets",
    "suraj520/customer-support-ticket-dataset": "kaggle_customer_support",
}


def get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "smartdesk-kb-builder"})
    with urllib.request.urlopen(request, timeout=90) as response:  # noqa: S310 (fixed https URLs)
        return response.read()


def fetch_hf(name: str, limit: int) -> None:
    rows: list[dict] = []
    for offset in range(0, limit, 100):
        payload = json.loads(get(HF_ROWS.format(name=name, offset=offset)))
        rows.extend(item["row"] for item in payload["rows"])
    target = OUT / f"{name.replace('/', '_')}.json"
    target.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"  {name}: {len(rows)} rows -> {target.relative_to(ROOT)}")


def fetch_kaggle(slug: str, folder: str) -> None:
    archive = OUT / f"{folder}.zip"
    archive.write_bytes(get(KAGGLE.format(slug=slug)))
    destination = OUT / folder
    destination.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.namelist():
            # Reject path traversal in untrusted archives.
            if Path(member).is_absolute() or ".." in Path(member).parts:
                raise ValueError(f"unsafe path in archive: {member}")
        bundle.extractall(destination)
    archive.unlink()
    print(f"  {slug} -> {destination.relative_to(ROOT)}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-kaggle", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    print("Hugging Face")
    for name, limit in HF_DATASETS.items():
        fetch_hf(name, limit)
    if not args.skip_kaggle:
        print("Kaggle")
        for slug, folder in KAGGLE_DATASETS.items():
            fetch_kaggle(slug, folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
