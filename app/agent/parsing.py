"""Deterministic reading of short replies. Confirmation is decided here, never by a language model."""

from __future__ import annotations

import re

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
# Strict rules for one whole address: no doubled or edge dots, hyphens only inside domain labels.
_LOCAL_PART = re.compile(r"[A-Za-z0-9_%+'-]+(?:\.[A-Za-z0-9_%+'-]+)*")
_DOMAIN = re.compile(r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,63}")
_BETWEEN_ADDRESSES = re.compile(r'[\s:;<>()\[\]"=]+')
TICKET_KEY = re.compile(r"\b[A-Za-z][A-Za-z0-9]*-\d+\b")

_YES_CORE = {
    "yes",
    "yeah",
    "yep",
    "sure",
    "ok",
    "okay",
    "confirm",
    "confirmed",
    "ahead",
    "raise",
    "create",
    "submit",
    "proceed",
}
_YES_FILLER = {
    "please",
    "go",
    "and",
    "i",
    "it",
    "the",
    "a",
    "ticket",
    "do",
    "that",
    "thats",
    "is",
    "correct",
    "looks",
    "good",
    "thanks",
    "thank",
    "you",
    "now",
    "for",
    "me",
    "this",
}
_NO_CORE = {"no", "nope", "cancel", "never", "stop", "dont", "not"}
_NO_FILLER = {
    "mind",
    "thanks",
    "thank",
    "you",
    "now",
    "it",
    "please",
    "create",
    "raise",
    "submit",
    "the",
    "a",
    "ticket",
    "need",
    "do",
    "want",
    "to",
    "that",
    "this",
    "nevermind",
    "all",
    "good",
    "for",
}
_RETRY_CORE = {"retry", "again"}
_EMAIL_FILLER = {"my", "email", "mail", "id", "is", "its", "here", "address", "work"}
# Replies to "Anything else?" that mean the employee has finished.
_DONE_CORE = {"no", "nope", "nah", "nothing", "bye", "goodbye", "done", "thanks", "thank"}
_DONE_FILLER = {
    "you",
    "so",
    "much",
    "very",
    "else",
    "more",
    "now",
    "all",
    "that",
    "thats",
    "is",
    "it",
    "im",
    "i",
    "am",
    "good",
    "great",
    "fine",
    "set",
    "ok",
    "okay",
    "for",
    "today",
    "at",
    "this",
    "the",
    "moment",
    "time",
    "a",
    "nice",
    "day",
    "have",
}
# Whole phrases, so that words like "need", "help" or "not" cannot end the chat on their own.
_DONE_PHRASES = re.compile(
    r"\b(all i needed|all i need|nothing else i need|no need|(nothing|more|else) to do|"
    r"for (your|the) help)\b"
)
_DONE_ALONE = re.compile(
    r"(thats (all|it)|that is (all|it)|(im|i am) (good|done|fine|all set)|all (good|done|set)|"
    r"not (now|at the moment|really))"
    r"( for (now|today))?"
)


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.casefold().replace("'", "").replace("’", ""))


def is_valid_email(address: str) -> bool:
    """A well-formed address. It cannot tell whether the mailbox exists."""
    local, at, domain = address.partition("@")
    if not at or len(address) > 254 or len(local) > 64:
        return False
    return bool(_LOCAL_PART.fullmatch(local) and _DOMAIN.fullmatch(domain))


def find_email(text: str) -> str | None:
    """The first valid address in the text.

    A whole word is judged, never a piece of it: "jane,doe@company.com" is a mistake to point out,
    not the address "doe@company.com".
    """
    for word in _BETWEEN_ADDRESSES.split(text):
        word = word.lstrip(",'").rstrip(".,!?'")  # sentence punctuation
        if "@" in word and is_valid_email(word):
            return word.casefold()
    return None


def looks_like_bad_email(text: str) -> bool:
    """A failed attempt at an address: contains "@", or is only "name at domain" (not a sentence)."""
    if find_email(text):
        return False
    spelled_out = re.fullmatch(
        r"\s*[\w.+-]+\s+at\s+[\w-]+(?:(?:\s+dot\s+|\.)[\w-]+)*\s*", text, re.IGNORECASE
    )
    no_at_sign = re.fullmatch(r"\s*[\w.+-]+\.(com|org|net|in|co)\s*", text, re.IGNORECASE)
    return "@" in text or bool(spelled_out or no_at_sign)


def is_yes(text: str) -> bool:
    """True only for a plain agreement. Anything extra ("yes but change...") is not a yes."""
    words = set(tokens(EMAIL.sub(" ", text)))
    return bool(words & _YES_CORE) and words <= (_YES_CORE | _YES_FILLER | _EMAIL_FILLER)


def is_no(text: str) -> bool:
    words = set(tokens(text))
    return bool(words & _NO_CORE) and words <= (_NO_CORE | _NO_FILLER)


def is_done(text: str) -> bool:
    """True only when the whole reply says there is nothing more to do."""
    said = " ".join(tokens(text))
    if _DONE_ALONE.fullmatch(said):
        return True
    rest, phrases = _DONE_PHRASES.subn(" nothing ", said)
    words = set(rest.split())
    if _DONE_ALONE.search(said):
        words -= {"not", "really"}
    return bool(words & _DONE_CORE or phrases) and words <= (_DONE_CORE | _DONE_FILLER)


def is_continue(text: str) -> bool:
    """A plain "yes" to "anything else?". A reply with a real request in it is not one."""
    words = set(tokens(text))
    agree = {"yes", "yeah", "yep", "yup", "sure", "ok", "okay"}
    filler = {"please", "there", "is", "i", "do", "have", "another", "one", "more", "question"}
    return bool(words & agree) and words <= (agree | filler)


def asks_for_more(text: str) -> bool:
    """A request for more detail that names no new subject: "tell me more", "can you elaborate"."""
    words = set(tokens(text))
    core = {"more", "elaborate", "further", "detail", "details", "detailed", "else"}
    filler = {
        "tell",
        "give",
        "share",
        "show",
        "explain",
        "me",
        "us",
        "can",
        "could",
        "would",
        "you",
        "please",
        "i",
        "need",
        "want",
        "to",
        "know",
        "some",
        "any",
        "anything",
        "something",
        "what",
        "info",
        "information",
        "about",
        "it",
        "this",
        "that",
        "on",
        "in",
        "the",
        "a",
        "is",
        "there",
    }
    return bool(words & core) and words <= (core | filler)


def is_retry(text: str) -> bool:
    words = set(tokens(text))
    return bool(words & _RETRY_CORE) and words <= (_RETRY_CORE | _YES_CORE | _YES_FILLER | {"try"})


def is_just_an_email(text: str) -> bool:
    if find_email(text) is None:
        return False
    return set(tokens(EMAIL.sub(" ", text))) <= (_EMAIL_FILLER | _YES_CORE | _YES_FILLER)


def choose_ticket(text: str, tickets: list[dict]) -> dict | None:
    """Which listed ticket did the user mean: by key, by position, or by words from its title."""
    for key in TICKET_KEY.findall(text):
        for ticket in tickets:
            if ticket["key"].casefold() == key.casefold():
                return ticket
    stripped = text.strip().casefold().rstrip(".")
    ordinals = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
    number = re.fullmatch(r"(?:number |no |#)?(\d{1,2})", stripped)
    position = (
        int(number.group(1))
        if number
        else next((n for word, n in ordinals.items() if word in tokens(text)), None)
    )
    if position is not None:
        return tickets[position - 1] if 1 <= position <= len(tickets) else None

    ignore = {
        "the",
        "one",
        "ticket",
        "about",
        "for",
        "my",
        "show",
        "me",
        "please",
        "issue",
        "with",
        "and",
        "that",
    }
    wanted = {w for w in tokens(text) if len(w) > 2} - ignore
    scores = [(len(wanted & set(tokens(t["summary"]))), t) for t in tickets]
    best = max((score for score, _ in scores), default=0)
    matches = [t for score, t in scores if score == best]
    return matches[0] if best > 0 and len(matches) == 1 else None
