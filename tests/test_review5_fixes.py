"""Regression tests for the fifth review round: one session identity (no network)."""

from __future__ import annotations

from bilinc.client import MAX_KEY_LENGTH

from llama_index.memory.bilinc.base import MAX_SESSION_ID_LENGTH, _session_hash
from tests.test_memory_bilinc import COMMIT, FakeTransport
from tests.test_review_fixes import block_for, msgs


def session_in_key(body: dict) -> str:
    """The session part of ``<prefix>.<session>.<16 hex>``."""
    return body["key"].rsplit(".", 2)[-2]


async def test_300_character_session_uses_the_same_hash_in_key_and_session_id() -> None:
    fake = FakeTransport({COMMIT: (201, {})})
    session = "x" * 300
    await block_for(fake).aput(msgs(), session_id=session)
    body = fake.calls[0]["json"]
    assert body["sessionId"] == _session_hash(session)
    assert session_in_key(body) == body["sessionId"]


async def test_short_session_is_the_same_raw_value_in_both() -> None:
    fake = FakeTransport({COMMIT: (201, {})})
    await block_for(fake).aput(msgs(), session_id="user-42")
    body = fake.calls[0]["json"]
    assert body["sessionId"] == "user-42" == session_in_key(body)


async def test_session_at_the_limit_stays_raw_in_both() -> None:
    fake = FakeTransport({COMMIT: (201, {})})
    session = "y" * MAX_SESSION_ID_LENGTH
    await block_for(fake).aput(msgs(), session_id=session)
    body = fake.calls[0]["json"]
    assert body["sessionId"] == session == session_in_key(body)


async def test_long_prefix_switches_both_to_the_hash() -> None:
    fake = FakeTransport({COMMIT: (201, {})})
    session = "z" * 60
    await block_for(fake, key_prefix="p" * 450).aput(msgs(), session_id=session)
    body = fake.calls[0]["json"]
    assert len(body["key"]) <= MAX_KEY_LENGTH
    assert body["sessionId"] == _session_hash(session) == session_in_key(body)
