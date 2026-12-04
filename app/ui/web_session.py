"""One browser conversation, without any web framework, so it can be tested.

Buttons carry the number of the turn that showed them. A button from an earlier turn does nothing,
so an old "Create ticket" or "Yes" can never answer a later question.
"""

from __future__ import annotations

import random
import threading
from dataclasses import dataclass

from app.agent.graph import Agent

# For each question the agent can pause on: (button label, the reply it sends).
BUTTONS = {
    "offer": (("Yes, raise a ticket", "yes"), ("No", "no")),
    "confirm": (("Create ticket", "yes"), ("Cancel", "no")),
    "more": (("Yes", "yes"), ("No", "no")),
    "duplicate": (("Add details to it", "yes"), ("No", "no")),
    "confirm_update": (("Apply update", "yes"), ("Cancel", "no")),
}


@dataclass(frozen=True)
class View:
    text: str
    buttons: tuple[tuple[str, str], ...]
    turn: int
    ended: bool


def as_markdown(text: str) -> str:
    """Keep the agent's line breaks: Markdown would otherwise join the lines together."""
    return "\n".join(f"{line}  " if line.strip() else "" for line in text.split("\n"))


class WebSession:
    def __init__(self, agent: Agent, thread_id: str) -> None:
        self._agent = agent
        self._thread = thread_id
        # A random start, so a button shown before a restart cannot match a new turn.
        self._turn = random.randrange(1, 10**9)
        self._lock = threading.RLock()
        self.ended = False
        self.messages = 0

    def send(self, text: str) -> View:
        with self._lock:
            self._turn += 1
            self.messages += 1
            if self.ended:
                return View(
                    "This chat has ended. Select New Chat to start again.", (), self._turn, True
                )
            reply = self._agent.send(self._thread, text)
            self.ended = reply.ended
            buttons = () if reply.ended else BUTTONS.get(reply.awaiting or "", ())
            return View(as_markdown(reply.text), buttons, self._turn, reply.ended)

    def press(self, turn: int, value: str) -> View | None:
        """A button press. None means the button is out of date and nothing was done."""
        with self._lock:
            if turn != self._turn or self.ended:
                return None
            return self.send(value)
