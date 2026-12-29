"""The current time, as the rest of the code stores it."""

from __future__ import annotations

from datetime import UTC, datetime


def utcnow() -> datetime:
    """Now, in UTC, as a naive datetime: what the database columns hold
    and what every stored timestamp is compared with."""
    return datetime.now(UTC).replace(tzinfo=None)
