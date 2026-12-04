# Sample conversations

The three flows from section 8 of the capstone brief, recorded on 29 November 2026. The closing lines of flows B and C were updated afterwards, when the agent gained automatic closing.

**How they were recorded:** real retrieval and language model, with tickets held in memory (practice mode), so `SD-101` and its `practice.invalid` link are not real Jira items. Jira creation was verified separately against a live service desk project. Wording varies slightly between runs.

## Flow A: answered from the knowledge base

```text
Employee: Hi, how do I reset my password?

Agent:    To reset your password, go to https://passwords.meridian.example.com, click 'Forgot Password',
          enter your employee ID, and follow the instructions sent to your registered mobile number
          or personal email. You'll verify your identity with a one-time code and approve the MFA
          prompt if you have your authenticator, then choose a new password. The new password will
          work within two minutes across all Meridian ID applications.

          Sources:
            - IT-01 Password Reset and Account Unlock

Employee: No, thanks!

Agent:    You're welcome! Have a great day.
```

## Flow B: not in the knowledge base, so a ticket is offered

```text
Employee: My monitor has been flickering for two days.

Agent:    I don't have a confirmed answer to that in the knowledge base. I can raise a support
          ticket so the right team can help. Would you like me to do that?

          If so, please share your work email address.

Employee: Sure, jane.doe@company.com

Agent:    Here's the ticket summary:

            Title: Monitor flickering for two days
            Description: The employee reported that their monitor has been flickering for two days.
            Category: IT
            Priority: Medium
            Email: jane.doe@company.com

          Shall I create this ticket? Reply "yes", tell me what to change, or "no" to cancel.

Employee: Yes, please.

Agent:    Done. Your ticket SD-101 has been created: https://practice.invalid/browse/SD-101

          Is there anything else I can help you with? (yes/no)

Employee: No.

Agent:    You're welcome! I'm closing this chat now. Have a great day.
```

## Flow C: ticket status

A new session, so the agent asks for the email again. The test script set the ticket's status and comment first, standing in for the support team.

```text
Employee: Any updates on my monitor ticket?

Agent:    Please share your work email address.

Employee: jane.doe@company.com

Agent:    SD-101: Monitor flickering for two days
          Status: In Progress
          Latest comments:
            - Support team: Replacement monitor ordered, delivery by Thursday.
          https://practice.invalid/browse/SD-101

          Is there anything else I can help you with? (yes/no)

Employee: No.

Agent:    You're welcome! I'm closing this chat now. Have a great day.
```
