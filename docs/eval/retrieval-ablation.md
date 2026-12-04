# Retrieval ablation (M7)

83 questions, each labelled with the chunk(s) that can answer it. MRR looks `10` results deep. Every system ran on the same questions. Latency is per query on this machine with query embeddings served from the local cache; an uncached OpenAI embedding call adds roughly 300 ms to dense and hybrid.

## Overall

| System | Hit@1 | Hit@3 | Hit@5 | MRR | Median latency |
|---|---|---|---|---|---|
| dense | 88.0% | 96.4% | 100.0% | 0.925 | 1126 ms |
| bm25 | 59.0% | 73.5% | 79.5% | 0.676 | 0 ms |
| hybrid | 77.1% | 90.4% | 91.6% | 0.841 | 1154 ms |
| hybrid + rerank | 83.1% | 94.0% | 97.6% | 0.893 | 1411 ms |

## By query style (MRR / Hit@1)

| Style | n | dense | bm25 | hybrid | hybrid + rerank |
|---|---|---|---|---|---|
| confusable | 6 | 0.917 / 83.3% | 0.621 / 50.0% | 0.917 / 83.3% | 0.750 / 50.0% |
| conversational | 8 | 1.000 / 100.0% | 0.212 / 12.5% | 0.498 / 37.5% | 0.838 / 75.0% |
| exact | 16 | 0.953 / 93.8% | 0.969 / 93.8% | 1.000 / 100.0% | 1.000 / 100.0% |
| keyword | 6 | 1.000 / 100.0% | 0.774 / 66.7% | 0.917 / 83.3% | 1.000 / 100.0% |
| paraphrase | 37 | 0.892 / 83.8% | 0.569 / 45.9% | 0.792 / 70.3% | 0.850 / 78.4% |
| typo | 10 | 0.900 / 80.0% | 0.950 / 90.0% | 0.950 / 90.0% | 0.950 / 90.0% |

## Is the difference real? (each system against `dense`, MRR, 95% bootstrap interval)

| System | MRR difference | 95% interval | Better / worse / same | Verdict |
|---|---|---|---|---|
| bm25 | -0.249 | [-0.350, -0.152] | 7 / 33 / 43 | worse |
| hybrid | -0.084 | [-0.155, -0.019] | 6 / 16 / 61 | worse |
| hybrid + rerank | -0.032 | [-0.095, +0.033] | 8 / 12 / 63 | not distinguishable from noise |

## Questions the final system misses at rank 1

- **R001** (paraphrase) "my sign-in credential has gone stale, where do I pick a new one" wanted IT-01 containing 'passwords.meridian.example.com'; first relevant at rank 4. Top results: IT-01 | I changed my password but my laptop still asks for; IT-02 | I got a new phone. How do I move MFA over?; IT-01 | How long until my new password works everywhere?
- **R005** (conversational) "hey so my phone fell in water last night and I can't approve logins on my laptop anymore, what do I do" wanted IT-02 containing 'identity verification'; first relevant at rank 2. Top results: IT-11 | Lost or stolen laptop; IT-02 | I lost my phone and my backup codes. Can I still l; IT-05 | Can I get administrator rights on my laptop?
- **R027** (paraphrase) "what do the different states of my support request mean" wanted IT-12 containing 'In Progress'; first relevant at not in top 10. Top results: IT-04 | Requesting software that is not in the catalogue; IT-04 | How do I request a software licence?; IT-10 | How to spot a phishing email
- **R028** (paraphrase) "how many days of paid time off do I get each year" wanted HR-01 containing 'Days per year'; first relevant at rank 10. Top results: HR-01 | How many earned leaves do I get and can I carry th; HR-01 | How many sick leaves do I get per year?; HR-01 | I joined on 1 July. How much casual and sick leave
- **R038** (conversational) "I want to work from my hometown for a couple of weeks, is that allowed and for how long" wanted HR-03 containing '10 working days'; first relevant at rank 5. Top results: HR-03 | Can I work from home five days a week?; HR-03 | Can I work from home during my first month?; HR-03 | Temporary arrangements
- **R039** (paraphrase) "what hours do I have to be reachable when working remotely" wanted HR-03 containing '10:30 to 16:30'; first relevant at rank 3. Top results: HR-03 | Communication while working remotely; HR-03 | How quickly do I have to reply to messages when wo; HR-03 | Expectations when working from home
- **R043** (paraphrase) "who do I speak to if a colleague keeps making unwelcome advances" wanted HR-06 containing 'Internal Committee'; first relevant at rank 4. Top results: HR-06 | What counts as harassment; HR-07 | What should I do if I see a colleague breaking the; HR-07 | Questions and reporting
- **R045** (paraphrase) "a client sent me a hamper at Diwali, can I keep it" wanted HR-07 containing 'accept it on behalf of Meridian or Accept it for Meridian'; first relevant at rank 2. Top results: HR-13 | If I receive a gift that I can't decline due to cu; HR-07 | If you cannot decline a gift; HR-12 | Public holidays 2026
- **R054** (paraphrase) "what should I bring with me on my first morning" wanted ONB-01 containing 'Documents to bring or documents should I bring'; first relevant at rank 2. Top results: ONB-01 | What do I do on my first day?; ONB-01 | What documents should I bring?; ONB-04 | What a buddy does
- **R063** (typo) "when do payslips get publised on the portal" wanted PAY-01 containing '2nd working day'; first relevant at rank 2. Top results: PAY-05 | Provident Fund (PF); PAY-01 | When do I get my payslip?; PAY-01 | Payslips
- **R065** (paraphrase) "what share of my CTC is the basic part" wanted PAY-02 containing '40 percent'; first relevant at rank 2. Top results: PAY-02 | What is included in my CTC?; PAY-02 | Components; PAY-02 | What percentage of CTC is basic salary?
- **R079** (confusable) "VPN says authentication failed after my password expired" wanted IT-03/IT-01 containing 'Expired password or password expired while I was travelling'; first relevant at rank 2. Top results: IT-03 | The VPN says authentication failed but my password; IT-03 | Common errors; IT-01 | My password expired while I was travelling and I c
- **R080** (confusable) "comp off approval when I am a manager myself" wanted HR-02 containing 'Regular employees or CEO approves comp off'; first relevant at rank 2. Top results: HR-02 | How to get approval and apply; HR-02 | Who approves comp off for managers and leadership?; HR-02 | When comp off is earned
- **R083** (confusable) "notice period after I am confirmed" wanted ONB-05 containing '60 days'; first relevant at rank 2. Top results: ONB-05 | Am I automatically confirmed after 6 months?; ONB-05 | What is the notice period during probation?; ONB-05 | What changes during probation
