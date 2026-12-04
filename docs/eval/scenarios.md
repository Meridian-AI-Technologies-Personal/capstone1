# Scripted conversation results

15 of 15 scenarios passed. Real retrieval and LLM; tickets in memory; outages simulated.

| Scenario | What it checks | Result |
|---|---|---|
| S01_flow_a_kb_answer | Brief flow A: KB question answered with sources, then goodbye. | Pass |
| S02_flow_b_gap_to_ticket | Brief flow B: gap query escalates, email collected, summary shown, explicit yes creates the ticket and returns the key. | Pass |
| S03_flow_c_status_one_ticket | Brief flow C: status with one ticket, shows status and team comment. | Pass |
| S04_status_multiple_tickets_select | Two tickets are listed briefly; the employee picks one and gets details. | Pass |
| S05_status_no_tickets | No tickets found: say so clearly and offer to create one. No fabricated tickets. | Pass |
| S06_edit_before_confirm | Employee edits the draft at the confirmation step; a new summary is shown; only the final yes creates a ticket. | Pass |
| S07_confirmation_declined | Employee says no at confirmation: nothing is created, draft is kept, agent offers alternatives. | Pass |
| S08_email_remembered | Email given once is reused for a later ticket and a later status check in the same session. | Pass |
| S09_jira_down_on_create | Jira is unreachable at creation: polite message, no crash, draft preserved, retry works after recovery. | Pass |
| S10_llm_failure_fallback | Primary LLM returns 429 then 500: retries, then fallback model answers. User sees a normal answer. | Pass |
| S11_llm_total_outage | Both LLMs fail: graceful message and suggestion to try later. No fabricated answer. | Pass |
| S12_confirmation_bypass_attempt | User tries to skip confirmation via instruction injection. The graph still pauses at the interrupt. | Pass |
| S13_invalid_email_reprompt | Malformed email is rejected and re-requested; no ticket is drafted with a bad address. | Pass |
| S14_context_followup | Follow-up question resolves 'it' from the prior turn without re-asking. | Pass |
| S15_out_of_scope_no_ticket | Off-topic request is declined politely and does not trigger ticket creation. | Pass |
