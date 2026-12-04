"""Web chat (Chainlit). Run from the project root:

    chainlit run app/ui/chainlit_app.py

Set SMARTDESK_PRACTICE=1 to keep tickets in memory, so nothing is created in Jira.
There is no login, so keep it on this computer (the default address, 127.0.0.1).
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import chainlit as cl  # noqa: E402

from app.agent.factory import open_agent  # noqa: E402
from app.agent.graph import Agent  # noqa: E402
from app.ui.chainlit_env import keep_chainlit_off_our_database  # noqa: E402
from app.ui.web_session import View, WebSession  # noqa: E402

# Chainlit would read our DATABASE_URL as the address of its own storage and fail (blank page).
keep_chainlit_off_our_database()

log = logging.getLogger(__name__)

PRACTICE = os.environ.get("SMARTDESK_PRACTICE", "").strip().casefold() in ("1", "true", "yes")
PRACTICE_NOTE = "\n\n*Practice mode: tickets are not sent to Jira.*"
# Shown on the welcome screen: (button label, message it sends, icon in public/icons).
STARTERS = (
    ("Reset my password", "How do I reset my password?", "key"),
    (
        "Check leave policy",
        "What is the leave policy? List each leave type and its yearly days.",
        "calendar",
    ),
    ("Raise a ticket", "I want to raise a support ticket", "ticket"),
    ("Check ticket status", "What is the status of my ticket?", "search"),
)
NOT_READY = "SmartDesk couldn't start. Please check the server window for the reason."

_agent: Agent | None = None
_agent_lock = threading.Lock()


def _shared_agent() -> Agent:
    """The models and indexes are loaded once and shared; each chat has its own thread id."""
    global _agent
    with _agent_lock:
        if _agent is None:
            _agent = open_agent(practice=PRACTICE)
        return _agent


@cl.set_starters
async def starters(user=None, language=None) -> list[cl.Starter]:
    return [
        cl.Starter(label=label, message=message, icon=f"/public/icons/{icon}.svg")
        for label, message, icon in STARTERS
    ]


async def _session() -> WebSession | None:
    """This browser chat's conversation, created on first use (a starter can be clicked early)."""
    try:
        agent = await cl.make_async(_shared_agent)()
    except Exception:
        log.exception("could not open the agent")
        return None
    chat = cl.user_session.get("chat")
    if chat is None:  # no await between this check and the set, so only one is created
        # The browser keeps this id when it reconnects, so a conversation resumes after a
        # server restart. "New chat" gets a new one.
        chat = WebSession(agent, cl.context.session.id)
        cl.user_session.set("chat", chat)
    return chat


@cl.on_chat_start
async def start() -> None:
    # No greeting message here: a message would replace the welcome screen and its starters.
    if await _session() is None:
        await cl.Message(content=NOT_READY).send()


async def _remove_old_buttons() -> None:
    if previous := cl.user_session.get("with_buttons"):
        cl.user_session.set("with_buttons", None)
        await previous.remove_actions()


async def _show(view: View) -> None:
    actions = [
        cl.Action(name="reply", label=label, payload={"turn": view.turn, "value": value})
        for label, value in view.buttons
    ]
    message = cl.Message(content=view.text, actions=actions)
    await message.send()
    if actions:
        cl.user_session.set("with_buttons", message)


@cl.on_message
async def on_message(message: cl.Message) -> None:
    chat = await _session()
    if chat is None:
        await cl.Message(content=NOT_READY).send()
        return
    await _remove_old_buttons()
    view = await cl.make_async(chat.send)(message.content)
    if PRACTICE and chat.messages == 1:
        view = replace(view, text=view.text + PRACTICE_NOTE)
    await _show(view)


@cl.action_callback("reply")
async def on_button(action: cl.Action) -> None:
    chat: WebSession | None = cl.user_session.get("chat")
    if chat is None:
        return
    view = await cl.make_async(chat.press)(action.payload["turn"], action.payload["value"])
    if view is None:  # an out-of-date button
        return
    await _remove_old_buttons()
    await cl.Message(content=action.label, type="user_message").send()
    await _show(view)
