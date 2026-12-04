"""Chainlit must not see our DATABASE_URL, and we must still keep our own copy of it."""

from app.ui.chainlit_env import keep_chainlit_off_our_database


def test_the_variable_is_read_by_us_first_and_then_hidden_from_chainlit():
    environ = {"DATABASE_URL": "postgresql://example/db", "OTHER": "kept"}
    order = []

    def read_settings():
        order.append(("read", environ.get("DATABASE_URL")))

    assert keep_chainlit_off_our_database(environ, read_settings) is True
    assert order == [("read", "postgresql://example/db")]  # our settings saw it before it went
    assert "DATABASE_URL" not in environ and environ["OTHER"] == "kept"


def test_nothing_happens_when_the_variable_is_not_set():
    environ = {"OTHER": "kept"}
    assert keep_chainlit_off_our_database(environ, lambda: None) is False
    assert environ == {"OTHER": "kept"}


def test_calling_it_twice_is_harmless():
    environ = {"DATABASE_URL": "x"}
    assert keep_chainlit_off_our_database(environ, lambda: None) is True
    assert keep_chainlit_off_our_database(environ, lambda: None) is False
