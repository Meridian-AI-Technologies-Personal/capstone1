"""The web chat's conversation logic, with the same fakes as the agent tests."""

from test_agent import EMAIL, Chat

from app.ui.web_session import WebSession, as_markdown


def web():
    chat = Chat()
    return WebSession(chat.agent, "web"), chat.tickets


def to_confirmation(session):
    session.send("My monitor is flickering")
    return session.send(EMAIL)


def values(view):
    return [value for _, value in view.buttons]


def test_buttons_follow_the_question_being_asked():
    session, _ = web()
    assert values(session.send("My monitor is flickering")) == ["yes", "no"]  # ticket offer
    confirm = session.send(EMAIL)
    assert confirm.buttons[0] == ("Create ticket", "yes")


def test_create_button_then_no_ends_the_chat():
    session, tickets = web()
    confirm = to_confirmation(session)
    done = session.press(confirm.turn, "yes")
    assert tickets.create_calls == 1 and values(done) == ["yes", "no"] and not done.ended
    goodbye = session.press(done.turn, "no")
    assert goodbye.ended and goodbye.buttons == () and "closing this chat" in goodbye.text
    assert "chat has ended" in session.send("hello").text


def test_an_old_yes_button_cannot_confirm_a_ticket():
    session, tickets = web()
    offer = session.send("My monitor is flickering")
    session.send(EMAIL)  # now waiting for confirmation
    assert session.press(offer.turn, "yes") is None
    assert tickets.create_calls == 0


def test_a_button_works_only_once():
    session, tickets = web()
    confirm = to_confirmation(session)
    assert session.press(confirm.turn, "yes") is not None
    assert session.press(confirm.turn, "yes") is None
    assert tickets.create_calls == 1


def test_typing_instead_of_pressing_still_works():
    session, tickets = web()
    to_confirmation(session)
    session.send("yes")
    assert tickets.create_calls == 1


def test_line_breaks_survive_markdown():
    assert as_markdown("Title: x\nPriority: Low\n\nOk?") == "Title: x  \nPriority: Low  \n\nOk?  "
