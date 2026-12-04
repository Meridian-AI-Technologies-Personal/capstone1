# Grounded answer evaluation

186 questions through the full path. Models that replied: gpt-4.1-mini.

| Measure | Count | Rate | 95% interval |
|---|---|---|---|
| Unanswerable: ticket offered (target at least 95%) | 31 of 31 | 100.0% | 89.0% to 100.0% |
| Answerable: answered | 150 of 155 | 96.8% | 92.7% to 98.6% |
| Answered golden questions with all required facts (literal wording) | 63 of 71 | 88.7% | 79.3% to 94.2% |
| Answered golden questions with all required facts (by meaning) | 71 of 71 | 100.0% | 94.9% to 100.0% |
| Answered benchmark questions citing a labelled chunk | 79 of 79 | 100.0% | 95.4% to 100.0% |

Model unavailable: 0. Latency median 4198 ms, p95 7566 ms; questions that reached the model: p95 7782 ms.

## Unanswerable questions that were answered (read every one)

None.

## Answerable questions that got a ticket offer

- "Can I accept a gift from a vendor?" (gate answer): a quote does not appear in source 2
- "which tunnel endpoint should I choose if I just want the closest one" (gate escalate): weak match (rerank -8.89, similarity 0.36)
- "I need Figma for a client pitch but it is not in the software store, who do I ask and what do I tell them" (gate escalate): weak match (rerank -7.06, similarity 0.41)
- "what do the different states of my support request mean" (gate check): the sources do not state: the meaning of all possible ticket statuses
- "how many days of paid time off do I get each year" (gate check): the sources do not state: the exact number of casual leave days per year

## Answered golden questions that failed the literal fact check

`reworded` means a judge model found the fact stated in other words; `omitted` means it is really missing.

- "How many sick leaves do I get per year?": missing '8 days' (reworded). Answer: You get 8 sick leaves per year. Sick leave cannot be carried forward or encashed. If you are absent for more than 2 consecutive days, a medical certificate is needed.
- "How does ESOP vesting work?": missing '25 percent' (reworded). Answer: ESOP vesting works on a standard schedule of 4 years with a 1-year cliff. This means 25% of your options vest after 12 months, and the remaining 75% vest monthly over the following 36 months.
- "Can I take earned leave during my probation?": missing 'after confirmation' (reworded). Answer: You cannot take earned leave during your probation period. Although earned leave accrues from your joining date, it can only be taken after you are confirmed. However, casual and sick leave are available to you from day one of joining.
- "My manager approved comp off by email but I did not apply in the system. Is that okay?": missing 'not officially recorded' (reworded). Answer: No, email approval alone is not enough. You must also apply for the comp off in the Meridian People leave management system to have it officially recorded and approved. If you forget to apply in the system after email approval, the comp off will not be officially recorded or approved. You should apply in Meridian People as soon as possible, within the 60-day validity period.
- "how many days off do i get when im ill": missing '8 days' (reworded). Answer: You get 8 sick leave days per year when you are ill. Sick leave cannot be carried forward or encashed. If you are absent for more than 2 consecutive days, you need to provide a medical certificate.
- "when do my stock options actually become mine": missing 'cliff' (reworded). Answer: Your stock options become yours when they vest. No options vest in the first 12 months. At 12 months, 25 percent of your options vest at once. After that, more options vest over time according to the plan.
- "I joined on 1 July. How many casual and sick leaves do I get this year?": missing 'pro-rata' (reworded). Answer: Since you joined on 1 July, you will receive roughly half of the annual casual and sick leaves this year. That means you get about 6 casual leave days and 4 sick leave days for this year.
- "VPN says authentication failed but my password works on email. What should I check?": missing 'date and time to automatic' (reworded). Answer: If your VPN says authentication failed but your password works on email, check that your MFA code is current and your phone clock is set to automatic. Also verify your password has not expired at https://passwords.meridian.example.com. If you recently changed your password, lock your laptop and sign in again to update cached credentials, then try reconnecting. If needed, reset your password at the self-service portal.

## Answered benchmark questions that cited no labelled chunk

None.
