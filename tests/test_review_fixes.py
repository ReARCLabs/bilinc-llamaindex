"""Regression tests for the 2026-11-26 code review findings (no network)."""

from __future__ import annotations

import logging

import pytest
from bilinc import CloudClient
from llama_index.core.base.llms.types import ChatMessage
from llama_index.core.memory import Memory

from llama_index.memory.bilinc import BilincMemoryBlock
from tests.test_memory_bilinc import COMMIT, RECALL, RECALL_RESPONSE, FakeTransport


def block_for(fake: FakeTransport, **kwargs) -> BilincMemoryBlock:
    client = CloudClient(api_key="test-key", transport=fake, read_retry_attempts=1)
    return BilincMemoryBlock(client=client, **kwargs)


def msgs(text: str = "I prefer short answers") -> list[ChatMessage]:
    return [ChatMessage(role="user", content=text)]


# Finding 4: Bilinc errors are logged and never break the turn ------------------


@pytest.mark.parametrize(
    "status, payload",
    [
        (401, {"error": "invalid_api_key", "message": "bad key"}),
        (429, {"error": "rate_limited", "message": "slow down"}),
        (402, {"error": "payment_required", "message": "credits used up"}),
        (422, {"error": "validation_error", "message": "bad query"}),
        (503, {"error": "runtime_unavailable", "message": "try later"}),
    ],
)
async def test_recall_errors_return_empty_and_warn(
    status: int, payload: dict, caplog: pytest.LogCaptureFixture
) -> None:
    fake = FakeTransport({RECALL: (status, payload)})
    with caplog.at_level(logging.WARNING, logger="llama_index.memory.bilinc.base"):
        assert await block_for(fake).aget(msgs()) == ""
    assert "Bilinc recall failed" in caplog.text


async def test_commit_errors_are_skipped_and_warn(caplog: pytest.LogCaptureFixture) -> None:
    fake = FakeTransport({COMMIT: (429, {"error": "rate_limited", "message": "slow down"})})
    with caplog.at_level(logging.WARNING, logger="llama_index.memory.bilinc.base"):
        await block_for(fake).aput(msgs(), session_id="s1")  # does not raise
    assert "Bilinc commit failed" in caplog.text


async def test_connection_error_is_skipped(caplog: pytest.LogCaptureFixture) -> None:
    from bilinc import BilincConnectionError

    def down(*args, **kwargs):
        raise BilincConnectionError(
            "Bilinc Cloud request failed: refused", code="connection_failed"
        )

    client = CloudClient(api_key="test-key", transport=down, read_retry_attempts=1)
    block = BilincMemoryBlock(client=client)
    with caplog.at_level(logging.WARNING):
        assert await block.aget(msgs()) == ""
        await block.aput(msgs())
    assert caplog.text.count("Bilinc") >= 2


async def test_missing_key_does_not_break_the_turn(caplog: pytest.LogCaptureFixture) -> None:
    block = BilincMemoryBlock()  # no key anywhere (conftest clears env and config)
    with caplog.at_level(logging.WARNING):
        assert await block.aget(msgs()) == ""
        await block.aput(msgs())
    assert "No Bilinc Cloud API key" in caplog.text


async def test_memory_turn_survives_bilinc_outage() -> None:
    fake = FakeTransport(
        {
            COMMIT: (503, {"error": "runtime_unavailable", "message": "down"}),
            RECALL: (503, {"error": "runtime_unavailable", "message": "down"}),
        }
    )
    memory = Memory.from_defaults(
        session_id="s1",
        token_limit=60,
        chat_history_token_ratio=0.3,
        token_flush_size=10,
        memory_blocks=[block_for(fake)],
    )
    for i in range(6):
        await memory.aput(ChatMessage(role="user", content=f"message {i} " + "word " * 10))
    history = await memory.aget()
    assert history  # the turn still gets its short-term history


# Finding 5: the session comes from aput/the block, not from message kwargs -----


async def test_session_from_aput_argument_without_message_tags() -> None:
    fake = FakeTransport({COMMIT: (201, {})})
    messages = msgs()
    await block_for(fake, key_prefix="p").aput(messages, session_id="A")
    body = fake.calls[0]["json"]
    assert body["key"].startswith("p.A.")
    assert body["sessionId"] == "A"
    assert "session_id" not in messages[0].additional_kwargs  # the caller's messages are untouched


async def test_same_content_in_two_sessions_gets_two_keys() -> None:
    fake = FakeTransport({COMMIT: (201, {})})
    block = block_for(fake)
    await block.aput(msgs(), session_id="A")
    await block.aput(msgs(), session_id="B")
    first, second = fake.calls
    assert first["json"]["key"] != second["json"]["key"]
    assert first["headers"]["Idempotency-Key"] != second["headers"]["Idempotency-Key"]


async def test_block_session_field_wins_over_the_call() -> None:
    # Round 2, finding 4: a session set on the block takes precedence.
    fake = FakeTransport({COMMIT: (201, {})})
    block = block_for(fake, session_id="field-session")
    await block.aput(msgs())
    await block.aput(msgs(), session_id="call-session")
    assert fake.calls[0]["json"]["sessionId"] == "field-session"
    assert fake.calls[1]["json"]["sessionId"] == "field-session"


async def test_short_term_flush_respects_accept_flag() -> None:
    fake = FakeTransport({COMMIT: (201, {})})
    block = block_for(fake, accept_short_term_memory=False)
    await block.aput(msgs(), from_short_term_memory=True, session_id="A")
    assert fake.calls == []


async def test_memory_passes_its_session_to_the_block() -> None:
    fake = FakeTransport({COMMIT: (201, {}), RECALL: (200, RECALL_RESPONSE)})
    memory = Memory.from_defaults(
        session_id="mem-session",
        token_limit=60,
        chat_history_token_ratio=0.3,
        token_flush_size=10,
        memory_blocks=[block_for(fake)],
    )
    for i in range(6):
        await memory.aput(ChatMessage(role="user", content=f"message {i} " + "word " * 10))
    commits = [c for c in fake.calls if c["path"] == COMMIT]
    assert commits and all(c["json"]["sessionId"] == "mem-session" for c in commits)
    assert all(".mem-session." in c["json"]["key"] for c in commits)
