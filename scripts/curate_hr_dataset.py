"""Curate the Hugging Face HR Q&A dataset into a Meridian knowledge-base document.


Usage:  python scripts/curate_hr_dataset.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "kb" / "source" / "strova-ai_hr-policies-qa-dataset.json"
OUTPUT = ROOT / "kb" / "raw" / "hr" / "HR-13-curated-policy-qa.md"

MAX_PER_THEME = 10
JACCARD_DUPLICATE = 0.6

# Rows that mention people, document-formatting trivia, or generic advice are not Meridian policy.
DROP_QUESTION = re.compile(
    r"Anishri|Saurabh|Drafted by|Reviewed\s*&\s*Approved|End of Policy|document workflow"
    r"|official document|alternatives to writing|same person draft|acknowledgment form"
    # Named individuals in committee rows.
    r"|\bM[rs]s?\.\s+[A-Z]|your company|our company"
    r"|threshold for gifts|value above which|above the allowed value",
    re.I,
)
# Answers that talk about "organizations in general" instead of stating a rule.
DROP_ANSWER = re.compile(
    r"your organi[sz]ation|organi[sz]ations|\btypically\b|\bgenerally\b|best practice|companies"
    # Vague threshold answers would contradict the concrete limits in HR-07.
    r"|specified value|exact value|determined by the company|your company"
    # Well-being and counselling rows would make the deliberate wellness gap (GAP-09) answerable.
    r"|mental health|well-being|wellbeing|counsel|burnout|stress"
    # The dataset names Slack and Google Workspace; the KB standardises on Microsoft Teams.
    r"|\bSlack\b|Google Workspace"
    # Vague process answers: better to leave them out so the agent escalates to a ticket
    # than to hedge ("organizational procedures", "promptly and thoroughly", "our company").
    r"|organi[sz]ational procedures|promptly and thoroughly|diversity and inclusion"
    r"|culture of|\bour company\b|appropriate action in line",
    re.I,
)
STOPWORDS = set(
    "a an the of to in on for and or is are be do does can i my me we you what how who why when "
    "if it at by with as that this there their they from not any will should would about which".split()
)

THEMES = [
    (
        "Work from home and remote work",
        r"\bwfh\b|work[- ]from[- ]home|remote|hybrid|scrum|ms teams|teams status",
    ),
    ("POSH committee and harassment complaints", r"\bposh\b|\bpcc\b|harass|sexual|complaint"),
    (
        "Confidentiality and company assets",
        r"company assets?|confidential information|company equipment|return(ing)? (company )?assets",
    ),
    ("Compensatory off and overtime", r"compensatory|comp[- ]?off|overtime|work-life|extra work"),
    ("Gifts and hospitality", r"\bgifts?\b|hospitality|entertainment"),
    ("Whistleblower reporting and protection", r"whistleblow|retaliat|anonymous|false report"),
    (
        "Anti-bribery and anti-corruption",
        r"brib|corrupt|compliance (team|officer)|facilitation|transaction",
    ),
    (
        "Code of conduct and workplace standards",
        r"code of conduct|conduct|standards?|values|culture|ethic|harass|discriminat|leadership",
    ),
    ("Policy governance and exceptions", r"polic(y|ies)|exception|violat|disciplin|review|update"),
]


# The source dataset contains the original company's real mailbox names. Map them to our own
# contact addresses (the POSH mailbox is our Internal Committee address from HR-06).
EMAIL_LOCAL_PARTS = {"posh": "ic"}


def rebrand_email(match: re.Match) -> str:
    local = match.group(1).lower()
    return f"{EMAIL_LOCAL_PARTS.get(local, local)}@meridian.example.com"


def clean(text: str) -> str:
    text = text.replace("�", "'")
    text = re.sub(r"([\w.+-]+)@kreedalabs\.com", rebrand_email, text, flags=re.I)
    text = re.sub(r"Kreeda Labs'", "Meridian's", text)
    text = text.replace("Kreeda Labs", "Meridian")
    return re.sub(r"\s+", " ", text).strip()


def tokens(question: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", question.lower()) if w not in STOPWORDS and len(w) > 2}


def theme_of(question: str, answer: str) -> str | None:
    haystack = f"{question} {answer}".lower()
    for name, pattern in THEMES:
        if re.search(pattern, question.lower()):
            return name
    for name, pattern in THEMES:
        if re.search(pattern, haystack):
            return name
    return None


def load_pairs() -> list[tuple[str, str]]:
    rows = json.loads(SOURCE.read_text(encoding="utf-8"))
    pairs = []
    for row in rows:
        messages = row["messages"]
        pairs.append((messages[1]["content"], messages[2]["content"]))
    return pairs


def main() -> int:
    pairs = load_pairs()
    kept: list[tuple[str, str, str]] = []
    seen: list[set[str]] = []
    dropped = {"meta": 0, "generic": 0, "duplicate": 0, "no_theme": 0}

    for question, answer in pairs:
        question, answer = clean(question), clean(answer)
        if DROP_QUESTION.search(question):
            dropped["meta"] += 1
            continue
        if DROP_ANSWER.search(answer):
            dropped["generic"] += 1
            continue
        q_tokens = tokens(question)
        if any(len(q_tokens & s) / max(len(q_tokens | s), 1) >= JACCARD_DUPLICATE for s in seen):
            dropped["duplicate"] += 1
            continue
        theme = theme_of(question, answer)
        if theme is None:
            dropped["no_theme"] += 1
            continue
        seen.append(q_tokens)
        kept.append((theme, question, answer))

    lines = [
        "---",
        "id: HR-13",
        "title: Curated HR Policy Questions and Answers",
        "domain: HR",
        "topic: policy-faq",
        "owner: People Operations and Compliance",
        "last_updated: 2026-10-01",
        'source: "hf:strova-ai/hr-policies-qa-dataset (curated: rebranded to Meridian, de-duplicated, generic and person-specific rows removed; generated by scripts/curate_hr_dataset.py)"',
        "---",
        "",
        "# Curated HR Policy Questions and Answers",
        "",
        "Additional employee questions on remote work, the POSH committee, confidentiality and "
        "company assets, compensatory off, gifts, whistleblowing, anti-bribery, the code of conduct "
        "and policy governance. They complement the full policy documents (HR-02, HR-03, HR-05, "
        "HR-06, HR-07, HR-08, HR-09 and HR-11).",
        "",
    ]
    total = 0
    for theme, _ in [(t, None) for t, _ in THEMES]:
        items = [(q, a) for t, q, a in kept if t == theme][:MAX_PER_THEME]
        if not items:
            continue
        lines += [f"## {theme}", ""]
        for question, answer in items:
            lines += [f"### {question}", answer, ""]
        total += len(items)

    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"read {len(pairs)} pairs, kept {total}, dropped {dropped}")
    print(f"wrote {OUTPUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
