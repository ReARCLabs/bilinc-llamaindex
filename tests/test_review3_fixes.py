"""Regression tests for the third code review round (no network)."""

from __future__ import annotations

import logging

import pytest
from bilinc.client import MAX_KEY_LENGTH

from llama_index.memory.bilinc import BilincMemoryBlock
from tests.test_memory_bilinc import COMMIT, FakeTransport
from tests.test_review_fixes import block_for, msgs

# 6. sessionId is sent as is; only the key may hash it ------------------------------


async def test_short_session_id_is_used_as_is() -> None:
    fake = FakeTransport({COMMIT: (201, {})})
    session = "s" * 100
    await block_for(fake).aput(msgs(), session_id=session)
    body = fake.calls[0]["json"]
    assert body["sessionId"] == session
    assert f".{session}." in body["key"]


async def test_long_session_id_is_hashed_in_key_and_session_field() -> None:
    fake = FakeTransport({COMMIT: (201, {})})
    session = "s" * 600
    await block_for(fake).aput(msgs(), session_id=session)
    body = fake.calls[0]["json"]
    assert body["sessionId"] != session and body["sessionId"].startswith("h")  # round 4
    assert session not in body["key"]
    assert len(body["key"]) <= MAX_KEY_LENGTH


async def test_two_long_sessions_get_two_keys() -> None:
    fake = FakeTransport({COMMIT: (201, {})})
    await block_for(fake).aput(msgs(), session_id="a" * 600)
    await block_for(fake).aput(msgs(), session_id="b" * 600)
    assert fake.calls[0]["json"]["key"] != fake.calls[1]["json"]["key"]


# 7. key_prefix is checked when writing, not at construction ------------------------


def test_long_key_prefix_is_accepted_at_construction() -> None:
    assert BilincMemoryBlock(key_prefix="p" * 600).key_prefix == "p" * 600


async def test_long_prefix_hashes_the_session_part() -> None:
    fake = FakeTransport({COMMIT: (201, {})})
    session = "s" * 60
    await block_for(fake, key_prefix="p" * 450).aput(msgs(), session_id=session)
    key = fake.calls[0]["json"]["key"]
    assert len(key) <= MAX_KEY_LENGTH
    assert session not in key and key.startswith("p" * 450 + ".h")


async def test_prefix_too_long_even_with_hash_is_skipped_with_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = FakeTransport({COMMIT: (201, {})})
    with caplog.at_level(logging.WARNING, logger="llama_index.memory.bilinc.base"):
        await block_for(fake, key_prefix="p" * 505).aput(msgs(), session_id="s1")
        await block_for(fake, key_prefix="p" * 600).aput(msgs())
    assert fake.calls == []
    assert caplog.text.count("were not saved") == 2


async def test_prefix_that_fits_without_session_still_writes() -> None:
    fake = FakeTransport({COMMIT: (201, {})})
    await block_for(fake, key_prefix="p" * 490).aput(msgs())
    assert len(fake.calls[0]["json"]["key"]) == 490 + 1 + 16
