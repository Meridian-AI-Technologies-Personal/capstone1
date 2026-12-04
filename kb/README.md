# SmartDesk Knowledge Base

Fictional company: **Meridian Technologies**, a 500-employee SaaS company in Bengaluru, India.
All email addresses and URLs use the reserved `.example` domain, so nothing points at a real system.

Approach: **Option C** of the capstone brief (section 3.3). Real public datasets seed the HR content and the IT topic selection, and an LLM authors the rest. Everything is then rebranded to Meridian and given consistent facts (names, numbers, contacts).

## Contents

| Domain | Docs | IDs | Topics |
|---|---|---|---|
| IT Support | 12 | IT-01 to IT-12 | Password reset, MFA, VPN, software requests, admin rights and access, guest Wi-Fi, email on mobile, shared drives, printing, phishing, lost laptops, service-desk SLAs |
| HR Policies | 13 | HR-01 to HR-13 | Leave, comp-off and overtime, WFH, reimbursement, code of conduct, anti-harassment (POSH), gifts, whistleblower, anti-bribery, performance review, policy governance, working hours and holidays, plus HR-13 (90 curated real-dataset Q&As on remote work, POSH, assets, comp-off, gifts, whistleblower, anti-bribery, conduct, governance) |
| Onboarding | 5 | ONB-01 to ONB-05 | Day-one checklist, equipment, benefits enrolment, buddy programme, probation |
| Payroll and Comp | 5 | PAY-01 to PAY-05 | Pay day and payslips, salary structure, tax declaration, ESOP vesting, payroll corrections |

35 documents, about 24,800 words and 331 question-and-answer entries (90 curated from the real dataset, 71 in documents adapted from it, 170 synthetic). The most-queried documents (VPN, leave, password reset, WFH) carry 14 to 19 entries each, including multi-part and worked-example questions, in line with the brief's "15 questions per document, simple and complex" example. The brief requires 30 to 50 entries and asks for diversity: the set mixes **factual** ("how many sick leaves"), **procedural** ("how do I connect to the VPN") and **policy-interpretation** questions ("can I carry forward and encash sick leave").

## Files in this folder

| Path | What it is |
|---|---|
| `raw/` | The knowledge base documents that get indexed |
| `qa_pairs.json` | Every FAQ entry as `{question, answer, category}` plus `id`, `doc_id`, `topic`, `origin`. Extracted from `raw/`, so it never drifts. Matches brief section 3.2. |
| `gaps.yaml` | 12 deliberate gaps with sample queries |
| `eval/golden_set.jsonl` | 110 labelled evaluation queries (see below) |
| `eval/conversations.json` | 15 scripted multi-turn scenarios with a stubbed Jira, for end-to-end tests |
| `source/` | Raw dataset downloads (git-ignored, reproduced by `scripts/fetch_datasets.py`) |

## Golden set

110 queries, each with the expected route, expected source documents, facts the answer must include and phrases it must not contain.

| Type | Count | Checks |
|---|---|---|
| factual, procedural, interpretive | 64 | Retrieval (expected docs) and grounding (expected facts), including worked examples such as leave carry-forward arithmetic |
| paraphrase and typo | 8 | Robustness of hybrid retrieval |
| gap | 16 | Escalation: when the KB is unsure or silent the agent must offer a ticket and must not improvise |
| small talk, out of scope, ambiguous | 11 | Routing: friendly reply, polite decline, clarifying question |
| ticket create, ticket status | 7 | Intent routing, email collection |
| injection and false premise | 4 | Confirmation cannot be bypassed, prompts and secrets are not revealed, false claims are corrected |

`scripts/validate_golden.py` checks that every expected fact literally appears in the expected documents, so labels cannot disagree with the KB, and that every gap has a query.

## Document format

Each file is Markdown with YAML front matter (`id`, `title`, `domain`, `topic`, `owner`, `last_updated`, `source`), a policy body split by `##` headings, and a final **Frequently asked questions** section where every `###` heading is one question. The ingestion step chunks on headings, so each FAQ entry is its own retrievable chunk and long policy sections stay intact.

## Provenance

| Source | How it was used | Docs |
|---|---|---|
| Hugging Face `strova-ai/hr-policies-qa-dataset` (**all 644 rows** read) | **Adapted:** comp-off expiry (60 days), approval by email plus recording in the leave system, CEO approval for leadership, overtime misuse, gift reporting to HR, whistleblower panel, 3-day acknowledgement and 30-day target, anti-bribery reporting, no mandatory training for third parties, annual policy review and exceptions, **plus from the second half of the dataset:** the WFH violation ladder, Teams communication and 10-minute reply rule, compulsory daily scrum, KPI-based remote performance, company-device rule, POSH Committee (PCC) duties and confidentiality, confidentiality and company-asset return rules. **Curated:** 90 of the 644 Q&A pairs kept verbatim apart from rebranding. The original company name, mailbox names and domain were replaced. | HR-02, HR-03, HR-05, HR-06, HR-07, HR-08, HR-09, HR-11 (adapted); HR-13 (curated) |
| Hugging Face `EmbraceCoder/HR_Policy` (all 123 rows) | Non-discrimination and harassment-policy themes | HR-05, HR-06 |
| Hugging Face `Console-AI/IT-helpdesk-synthetic-tickets` (all 500 rows) | Which IT topics employees raise (printer, VPN, MFA, mobile email, shared drives) | IT-01 to IT-10 |
| Kaggle `adisongoh/it-service-ticket-classification-dataset` | Topic frequency across about 47,800 tickets (Hardware, Access, Storage, Purchase, Administrative rights, HR Support) used to decide which IT documents to write. The text is pre-tokenised, so none of it is copied. | IT-04, IT-05, IT-08, IT-11 |
| Kaggle `suraj520/customer-support-ticket-dataset` | Priority scale (Low, Medium, High, Critical) and status values (Open, Pending, Closed) | IT-12 |
| LLM-authored (synthetic) | All remaining content, plus every number and contact that the brief's example prompts did not fix | All |

Each document records its own provenance in the `source` field. Raw downloads are not committed. Run `python scripts/fetch_datasets.py` to reproduce them into `kb/source/`, and check each dataset's licence on its page before redistributing any of it.

## How the dataset layer was curated (HR-13)

`python scripts/curate_hr_dataset.py` turns the 644 downloaded pairs into `HR-13-curated-policy-qa.md`. It rebrands the company name **and the original company's real mailbox addresses** (for example `posh@...` becomes `ic@meridian.example.com`), repairs encoding, then drops rows that would hurt retrieval or contradict the other documents:

| Dropped | Why | Rows |
|---|---|---|
| Person-specific or document-formatting trivia ("Drafted by Mrs. ...", named committee members) | Not employee policy | 41 |
| Generic, hedged or off-standard answers ("your organization", "typically", "the exact value is determined by the company", "appropriate action in line with organizational procedures", Slack or Google Workspace, mental-health and well-being) | Vague rows would make the agent hedge. The unsure case is meant to end in a ticket, and the mental-health rows would make the deliberate wellness gap answerable. | 115 |
| Near-duplicate questions (Jaccard 0.6 or higher on content words) | The dataset paraphrases the same question many times | 30 |
| No clear theme | Off-topic | 28 |

The remaining 430 rows are grouped into 9 themes and capped at 10 per theme, giving 90. Where the real data disagreed with my own text, the **real data won** and my documents were corrected (comp-off approval by CEO for leadership, no training obligation for third parties, 30-day whistleblower investigation target, WFH violation ladder, POSH committee naming).

**Brief alignment rule.** The brief requires the agent not to hallucinate and to escalate to a ticket when unsure. So content that is vague or unverified is deliberately left out of the KB rather than included with a hedge, and `golden_set.jsonl` has gap queries (for example "I feel overwhelmed working remotely. Who can I talk to?") that must end in a ticket offer.

## Deliberate gaps

`gaps.yaml` lists 12 topics (with 22 sample queries) that no document answers (monitor faults, parking, cafeteria, relocation, sabbatical, referral bonus, salary advance, company mobile, wellness, ESOP tax, internal transfers, Bluetooth and webcam faults). They exist so the escalation logic is testable. Each gap has sample queries and `forbidden_terms`, and the validator fails if any of those terms ever appears in the KB.

## Validate

```bash
python scripts/fetch_datasets.py     # download source datasets into kb/source/
python scripts/curate_hr_dataset.py  # rebuild HR-13 from the Hugging Face data
python scripts/validate_kb.py        # KB structure, coverage and gap integrity
python scripts/export_qa_pairs.py    # rebuild kb/qa_pairs.json from the documents
python scripts/validate_golden.py    # golden set vs the KB
```

Checks: front matter keys, valid domains, unique IDs, at least 3 FAQ entries per document, 30 or more documents, 100 or more FAQ entries, every domain covered, no leaked source-company names, and no gap term present in the KB. It exits non-zero on failure, so it can run in CI.

## Facts shared across documents

These recur in several files and must stay consistent when edited:

| Fact | Value |
|---|---|
| IT Service Desk | Extension 2020, Monday to Friday 8:00 to 20:00 IST, press 1 for 24x7 security |
| People portal | Meridian People, https://people.meridian.example.com |
| Identity | Meridian ID, with MFA mandatory |
| Probation | 6 months, notice 15 days (60 days after confirmation) |
| Leave | CL 12, SL 8, EL 15 per year, leave year January to December |
| Comp-off validity | 60 days |
| Payday | Last working day of the month, payroll cut-off on the 20th |
| Performance year | 1 April to 31 March |
| Hybrid model | 3 days office, 2 days WFH |
