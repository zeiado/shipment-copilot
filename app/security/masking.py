"""Mask email addresses and phone numbers before text is logged, audited or traced.

The patterns are deliberately narrow, because over-masking destroys the data that logs exist
for. They must NOT touch dates (2026-12-14), tracking IDs (KF100000001), money (2,500 EUR),
times (17:00) or weights (31.5 kg). So a phone number is only recognised when it starts with
"+" and a country code (+44 20 7946 0123) or is a local number starting with 0 and split
into groups (020 7946 0123). Tests pin down both sides.
"""

import logging
import re
from typing import Any

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
PHONE = re.compile(
    r"(?<![\w+])"  # not glued to a word or another number
    r"(?:\+\d{1,3}[ .-]?(?:\(\d{1,4}\)[ .-]?)?\d{1,4}(?:[ .-]?\d{2,4}){1,4}"  # +44 20 7946 0123
    r"|0\d{2,4}[ .-]\d{3,4}[ .-]?\d{3,4})"  # 020 7946 0123
    r"(?![\w])"
)
EMAIL_MASK, PHONE_MASK = "[EMAIL]", "[PHONE]"


def mask_text(text: str) -> str:
    return PHONE.sub(PHONE_MASK, EMAIL.sub(EMAIL_MASK, text))


def mask_data(value: Any) -> Any:
    """Recursively mask every string inside dicts, lists and tuples (dict keys included)."""
    if isinstance(value, str):
        return mask_text(value)
    if isinstance(value, dict):
        return {mask_data(k): mask_data(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(mask_data(v) for v in value)
    return value


class PIIMaskingFilter(logging.Filter):
    """Logging filter: formats the message with its arguments, masks it, and stores the
    result, so neither the format string nor any argument can carry personal data through."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = mask_text(record.getMessage())
        record.args = None
        return True


def configure_logging(level: int = logging.INFO) -> None:
    """Attach the masking filter to every root handler. Call once at process start
    (API server, CLIs). Idempotent."""
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    root.setLevel(level)
    for handler in root.handlers:
        if not any(isinstance(f, PIIMaskingFilter) for f in handler.filters):
            handler.addFilter(PIIMaskingFilter())
