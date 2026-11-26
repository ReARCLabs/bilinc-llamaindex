"""Regression tests for the second code review round (2026-11-26, no network)."""

from __future__ import annotations

from bilinc.client import MAX_KEY_LENGTH
from llama_index.core.base.llms.types import ChatMessage
from llama_index.core.memory import Memory

from tests.test_memory_bilinc import COMMIT, FakeTransport
from tests.test_review_fixes import block_for, msgs

# Finding 4: the block's session_id is used even though Memory passes its own ---


async def test_block_session_wins_inside_memory() -> None:
    fake = FakeTransport({COMMIT: (201, {})})
    memory = Memory.from_defaults(
        session_id="memory-uuid",
        token_limit=60,
        chat_history_token_ratio=0.3,
        token_flush_size=10,
        memory_blocks=[block_for(fake, session_id="user-42")],
    )
    for i in range(6):
        await memory.aput(ChatMessage(role="user", content=f"message {i} " + "word " * 10))
    commits = [c for c in fake.calls if c["path"] == COMMIT]
    assert commits
    assert all(c["json"]["sessionId"] == "user-42" for c in commits)
    assert all(".user-42." in c["json"]["key"] for c in commits)


async def test_memory_session_used_when_block_has_none() -> None:
    fake = FakeTransport({COMMIT: (201, {})})
    await block_for(fake).aput(msgs(), session_id="memory-uuid")
    assert fake.calls[0]["json"]["sessionId"] == "memory-uuid"


# Finding 6: long or blank session IDs do not make writes fail -----------------


async def test_long_session_id_is_hashed_in_the_key() -> None:
    fake = FakeTransport({COMMIT: (201, {})})
    long_id = "s" * 600
    await block_for(fake).aput(msgs(), session_id=long_id)
    body = fake.calls[0]["json"]
    assert len(body["key"]) <= MAX_KEY_LENGTH
    assert long_id not in body["key"]
    assert body["sessionId"] != long_id and body["sessionId"].startswith("h")
    # A different long ID gives a different key.
    await block_for(fake).aput(msgs(), session_id="t" * 600)
    assert fake.calls[1]["json"]["key"] != body["key"]


async def test_medium_session_id_is_hashed_in_key_but_sent_as_is() -> None:
    fake = FakeTransport({COMMIT: (201, {})})
    medium = "m" * 100
    await block_for(fake).aput(msgs(), session_id=medium)
    body = fake.calls[0]["json"]
    assert medium not in body["key"]
    assert body["sessionId"] == medium


async def test_blank_session_id_is_ignored() -> None:
    fake = FakeTransport({COMMIT: (201, {})})
    await block_for(fake).aput(msgs(), session_id="   ")
    await block_for(fake, session_id="  ").aput(msgs(), session_id="real")
    first, second = fake.calls
    assert "sessionId" not in first["json"]
    assert first["json"]["key"].count(".") == 2  # "<prefix>.<hash>" with the default prefix
    assert second["json"]["sessionId"] == "real"


async def test_session_id_is_trimmed() -> None:
    fake = FakeTransport({COMMIT: (201, {})})
    await block_for(fake).aput(msgs(), session_id="  abc  ")
    assert fake.calls[0]["json"]["sessionId"] == "abc"
    assert ".abc." in fake.calls[0]["json"]["key"]
