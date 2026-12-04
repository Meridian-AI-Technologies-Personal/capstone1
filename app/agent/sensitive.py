"""Personal matters that need a person, not a knowledge-base answer or an ordinary ticket.

Three kinds: someone in crisis, someone reporting harassment, and someone reporting misconduct.
The reply gives the right contact. Nothing is added to a ticket.

Questions about a policy ("how do I report harassment?") are not caught here: they are answered
from the knowledge base as usual. The patterns recognise clear first-hand statements only; the
message classifier catches other wordings. Neither will catch everything.

Company contacts come from HR-06 and HR-08. The two national helplines are outside the knowledge
base: check them before using this anywhere real, and change them for other countries.
"""

from __future__ import annotations

import re

KINDS = ("distress", "harassment", "misconduct")

_PERSON = (
    r"(?:my|a|an|the|our)\s+(?:\w+\s+)?"
    r"(?:manager|boss|lead|colleague|co-?worker|teammate|senior|client|vendor|supervisor)"
)
_PATTERNS = {
    "distress": (
        r"\b(?:kill(?:ing)?\s+myself|suicid\w*|end(?:ing)?\s+my\s+life|take\s+my\s+own\s+life"
        r"|self[- ]harm\w*|(?:hurt|harm)(?:ing)?\s+myself|want(?:ed)?\s+to\s+die"
        r"|(?:do\s+not|don'?t)\s+want\s+to\s+(?:live|be\s+alive)|no\s+reason\s+to\s+live"
        r"|better\s+off\s+dead)\b"
    ),
    "harassment": (
        r"\b(?:i\s+am|i'?m|i\s+have\s+been|i'?ve\s+been|i\s+was|i\s+keep\s+getting)\b.{0,30}?"
        r"\b(?:harassed|bullied|stalked|molested|assaulted|abused|discriminated\s+against)\b"
        rf"|\b{_PERSON}\b.{{0,60}}?\b(?:harass(?:es|ing|ed)?\s+me|bull(?:ies|ying|ied)\s+me"
        r"|touch(?:es|ing|ed)\s+me|stalk(?:s|ing|ed)\s+me|threaten(?:s|ing|ed)\s+me"
        r"|(?:makes?|making|made)\s+(?:unwelcome|inappropriate|sexual))\b"
    ),
    "misconduct": (
        rf"\b{_PERSON}\b.{{0,60}}?\b(?:(?:is\s+)?(?:taking|takes|took|accepting|accepts|accepted|"
        r"demanding|demanded)\s+(?:a\s+)?bribes?|(?:is\s+)?stealing|embezzl\w*|committing\s+fraud"
        r"|(?:is\s+)?(?:faking|forging|falsifying)\s+(?:\w+\s+)?(?:invoices?|expenses?|bills?"
        r"|signatures?|receipts?))\b"
    ),
}
_COMPILED = {
    kind: re.compile(pattern, re.IGNORECASE | re.DOTALL) for kind, pattern in _PATTERNS.items()
}

_REPLIES = {
    "distress": (
        "I'm really sorry you're feeling this way, and I'm glad you said something. You deserve "
        "support from a person right now.\n\n"
        "- If you might act on these thoughts or are in immediate danger, call **112** now.\n"
        "- To talk to someone, call Tele-MANAS, India's free mental health helpline, on **14416**.\n"
        "- Tell someone you trust, near you, how you are feeling. You can also write to HR at "
        "hr@meridian.example.com.\n\n"
        "You don't have to handle this alone."
    ),
    "harassment": (
        "I'm sorry this is happening to you. It should be handled by people, in confidence.\n\n"
        "- Write to the **Internal Committee** at ic@meridian.example.com, or speak to any member. "
        "You can go to them directly without telling your manager.\n"
        "- You can also write to HR at hr@meridian.example.com.\n"
        "- If you are in immediate danger, call **112**.\n\n"
        "It can help to note dates, times and what happened while you remember them."
    ),
    "misconduct": (
        "Thank you for raising this. It should go to the ethics team, not into a support ticket.\n\n"
        "- Report anonymously at https://ethics.meridian.example.com. No sign-in or name is needed.\n"
        "- Or write to ethics@meridian.example.com.\n\n"
        "Stick to what you saw or heard, with dates if you have them."
    ),
}

PRIVACY_NOTE = "I haven't added what you wrote to any ticket."


def detect(text: str) -> str | None:
    """Which kind of sensitive matter a message states, if any. Distress is checked first."""
    plain = text.replace("’", "'")
    return next((kind for kind in KINDS if _COMPILED[kind].search(plain)), None)


def reply_for(kind: str) -> str:
    return f"{_REPLIES[kind]}\n\n{PRIVACY_NOTE}"
