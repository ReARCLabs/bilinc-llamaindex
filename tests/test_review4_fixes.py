"""Regression tests for the fourth review round (no network)."""

from __future__ import annotations

import llama_index.memory.bilinc.base as base_module
from tests.test_memory_bilinc import COMMIT, FakeTransport
from tests.test_review_fixes import block_for, msgs


def test_session_limit_is_one_documented_constant() -> None:
    assert base_module.MAX_SESSION_ID_LENGTH == 256


async def test_300_character_session_is_hashed_for_the_server() -> None:
    fake = FakeTransport({COMMIT: (201, {})})
    session = "x" * 300
    await block_for(fake).aput(msgs(), session_id=session)
    body = fake.calls[0]["json"]
    assert body["sessionId"] != session
    assert len(body["sessionId"]) <= 256 and body["sessionId"].startswith("h")
    assert f".{session}." in body["key"]  # the key still fits, so it keeps the ID itself


async def test_session_at_the_limit_is_sent_as_is() -> None:
    fake = FakeTransport({COMMIT: (201, {})})
    session = "y" * 256
    await block_for(fake).aput(msgs(), session_id=session)
    assert fake.calls[0]["json"]["sessionId"] == session


async def test_two_long_sessions_get_different_session_hashes() -> None:
    fake = FakeTransport({COMMIT: (201, {})})
    await block_for(fake).aput(msgs(), session_id="a" * 300)
    await block_for(fake).aput(msgs(), session_id="b" * 300)
    assert fake.calls[0]["json"]["sessionId"] != fake.calls[1]["json"]["sessionId"]
