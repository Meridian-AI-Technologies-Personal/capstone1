"""Mask email addresses and secrets in everything the application logs."""

from __future__ import annotations

import logging
import re
import traceback

from app.core.safety import redact_secrets

_EMAIL = re.compile(r"\b([A-Za-z0-9])[A-Za-z0-9._%+'-]*(@[A-Za-z0-9.-]+\.[A-Za-z]{2,})")
_MARK = "_smartdesk_masking"


def mask(text: str) -> str:
    """jane.doe@company.com becomes j***@company.com; secrets are removed."""
    return _EMAIL.sub(r"\1***\2", redact_secrets(text)[0])


def install_log_masking() -> None:
    """Mask every log record as it is created, whichever handler later writes it."""
    previous = logging.getLogRecordFactory()
    if getattr(previous, _MARK, False):
        return

    def factory(*args, **kwargs) -> logging.LogRecord:
        record = previous(*args, **kwargs)
        try:
            record.msg, record.args = mask(record.getMessage()), ()
            if record.exc_info and record.exc_info[0]:
                record.exc_text = mask("".join(traceback.format_exception(*record.exc_info)))
        except Exception:  # a badly formed log call must not break the application
            record.msg, record.args = "(unreadable log message)", ()
        return record

    setattr(factory, _MARK, True)
    logging.setLogRecordFactory(factory)
