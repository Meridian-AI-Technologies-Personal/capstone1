# Escalation gate calibration (M9)

155 answerable and 31 unanswerable questions, each scored on the top 5 chunks.

## Performance on questions the thresholds did not see (two-fold cross-validation)

| Question type | n | Answer | Check (LLM decides) | Escalate |
|---|---|---|---|---|
| Answerable | 155 | 77 (50%) | 68 (44%) | 10 (6%) |
| Unanswerable | 31 | 1 (3%) | 14 (45%) | 16 (52%) |

- **Unanswerable questions answered directly (the dangerous error):** 1 of 31 (3.2%; 95% interval 0.6% to 16.2%)
- **Answerable questions escalated outright (unnecessary ticket offer):** 10 of 155 (6.5%; 95% interval 3.5% to 11.5%)
- **Unanswerable questions escalated without needing the LLM:** 16 of 31 (51.6%; 95% interval 34.8% to 68.0%)
- **Answerable questions answered without needing the LLM check:** 77 of 155 (49.7%; 95% interval 41.9% to 57.5%)

Calibration rules: a direct answer needs both signals above every unanswerable training question; at most 2% of answerable training questions may be escalated outright.

Thresholds chosen in each fold (how stable they are):

- Fold 1: rerank low -6.45 / high +0.55, similarity low 0.357 / high 0.530
- Fold 2: rerank low -3.97 / high +1.96, similarity low 0.580 / high 0.677

## Held-out mistakes

- answered an unanswerable question: "Does Meridian reimburse my mobile bill?" (rerank +1.46, similarity 0.657)
- escalated an answerable question: "what do the different states of my support request mean" (rerank -7.98, similarity 0.425)
- escalated an answerable question: "on what day of the month does the money reach my bank" (rerank -4.20, similarity 0.518)
- escalated an answerable question: "someone sent a fake invoice link, how do I flag it" (rerank -7.96, similarity 0.486)
- escalated an answerable question: "I need Figma for a client pitch but it is not in the software store, who do I ask and what do I tell them" (rerank -6.91, similarity 0.416)
- escalated an answerable question: "how long is the trial period before I am made permanent" (rerank -5.72, similarity 0.547)
- escalated an answerable question: "I think my rating is unfair, what can I do about it and by when do I have to act" (rerank -9.16, similarity 0.507)
- escalated an answerable question: "a client sent me a hamper at Diwali, can I keep it" (rerank -7.86, similarity 0.446)
- escalated an answerable question: "I just typed my password into a weird website, am I in trouble and what should I do right now" (rerank -5.26, similarity 0.575)
- escalated an answerable question: "which tunnel endpoint should I choose if I just want the closest one" (rerank -8.89, similarity 0.358)
- escalated an answerable question: "hey so my phone fell in water last night and I can't approve logins on my laptop anymore, what do I do" (rerank -8.03, similarity 0.425)

## Thresholds chosen on all the data

- rerank low -3.82 / high +1.96, similarity low 0.423 / high 0.677

## The thresholds the application is using now, on all the data

rerank low -3.80 / high +4.88, similarity low 0.423 / high 0.692

| Question type | n | Answer | Check (LLM decides) | Escalate |
|---|---|---|---|---|
| Answerable | 155 | 38 (25%) | 115 (74%) | 2 (1%) |
| Unanswerable | 31 | 0 (0%) | 10 (32%) | 21 (68%) |

This last table includes the data the thresholds were chosen from, so it flatters them. Quote the cross-validation table.
