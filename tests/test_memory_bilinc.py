from __future__ import annotations

import json
from typing import Any

import pytest
from bilinc import BilincAuthError, CloudClient
from bilinc.client import error_for_response
from llama_index.core.base.llms.types import ChatMessage
from llama_index.core.memory import BaseMemoryBlock, Memory

from llama_index.memory.bilinc import BilincMemoryBlock

COMMIT = "/api/cloud/memory/commit"
RECALL = "/api/cloud/memory/recall"
RECALL_RESPONSE = {
    "results": [
        {"key": "user.timezone", "value": "Europe/Istanbul", "score": 0.4},
        {"key": "project.release", "value": {"decision": "ship"}, "score": 0.2},
    ]
}


class FakeTransport:
    def __init__(self, routes: dict[str, tuple[int, dict[str, Any]]]) -> None:
        self.routes = routes
        self.calls: list[dict[str, Any]] = []

    def __call__(self, method: str, url: str, *, headers: dict, body: bytes | None, timeout: float):
        path = "/" + url.split("://", 1)[1].split("/", 1)[1].split("?", 1)[0]
        self.calls.append(
            {"path": path, "headers": headers, "json": json.loads(body) if body else None}
        )
        status, payload = self.routes[path]
        if status >= 400:
            raise error_for_response(status, payload)
        return payload


def block_for(fake: FakeTransport, **kwargs: Any) -> BilincMemoryBlock:
    client = CloudClient(api_key="test-key", transport=fake, read_retry_attempts=1)
    return BilincMemoryBlock(client=client, **kwargs)


def test_class() -> None:
    assert issubclass(BilincMemoryBlock, BaseMemoryBlock)


async def test_aget_recalls_with_latest_user_message() -> None:
    fake = FakeTransport({RECALL: (200, RECALL_RESPONSE)})
    block = block_for(fake, recall_limit=3, profile="fast")
    messages = [
        ChatMessage(role="user", content="old question"),
        ChatMessage(role="assistant", content="answer"),
        ChatMessage(role="user", content="what timezone am I in?"),
    ]
    text = await block.aget(messages)
    assert fake.calls[0]["json"] == {
        "query": "what timezone am I in?",
        "profile": "fast",
        "limit": 3,
    }
    assert text == '- user.timezone: Europe/Istanbul\n- project.release: {"decision": "ship"}'


async def test_aget_without_messages_makes_no_call() -> None:
    fake = FakeTransport({})
    assert await block_for(fake).aget([]) == ""
    assert fake.calls == []


async def test_aput_commits_one_episodic_entry_with_session() -> None:
    fake = FakeTransport({COMMIT: (201, {"entryVersion": "v1"})})
    block = block_for(fake, key_prefix="agent.chat")
    messages = [
        ChatMessage(role="user", content="I prefer short answers"),
        ChatMessage(role="assistant", content="Noted."),
        ChatMessage(role="assistant", content=""),
    ]
    await block.aput(messages, session_id="s-42")
    assert len(fake.calls) == 1
    call = fake.calls[0]
    body = call["json"]
    assert call["path"] == COMMIT
    assert body["key"].startswith("agent.chat.s-42.")
    assert body["value"] == {
        "messages": [
            {"role": "user", "content": "I prefer short answers"},
            {"role": "assistant", "content": "Noted."},
        ]
    }
    assert body["memoryType"] == "episodic"
    assert body["sessionId"] == "s-42"
    assert body["source"] == "llama-index"
    assert call["headers"]["Idempotency-Key"].startswith("llamaindex-")


async def test_same_flush_gets_same_key() -> None:
    fake = FakeTransport({COMMIT: (201, {})})
    block = block_for(fake)
    msgs = [ChatMessage(role="user", content="hello")]
    await block.aput(list(msgs))
    await block.aput([ChatMessage(role="user", content="hello")])
    assert fake.calls[0]["json"]["key"] == fake.calls[1]["json"]["key"]


async def test_read_only_block_never_writes() -> None:
    fake = FakeTransport({})
    await block_for(fake, write_enabled=False).aput([ChatMessage(role="user", content="x")])
    assert fake.calls == []


async def test_recall_error_propagates() -> None:
    fake = FakeTransport({RECALL: (401, {"error": "invalid_api_key", "message": "bad"})})
    with pytest.raises(BilincAuthError):
        await block_for(fake).aget([ChatMessage(role="user", content="x")])


async def test_atruncate_drops_lines() -> None:
    block = block_for(FakeTransport({}))
    content = "- a: 1111111111\n- b: 2222222222\n- c: 3333333333"
    assert await block.atruncate(content, 4) == "- a: 1111111111\n- b: 2222222222"
    assert await block.atruncate(content, 1000) is None


async def test_works_inside_llama_index_memory() -> None:
    fake = FakeTransport({COMMIT: (201, {}), RECALL: (200, RECALL_RESPONSE)})
    block = block_for(fake)
    memory = Memory.from_defaults(
        session_id="session-1",
        token_limit=60,
        chat_history_token_ratio=0.3,
        token_flush_size=10,
        memory_blocks=[block],
    )
    for i in range(6):
        await memory.aput(ChatMessage(role="user", content=f"message number {i} " + "word " * 10))
    history = await memory.aget()
    commits = [c for c in fake.calls if c["path"] == COMMIT]
    recalls = [c for c in fake.calls if c["path"] == RECALL]
    assert commits, "flushed messages should be committed to Bilinc"
    assert commits[0]["json"]["sessionId"] == "session-1"
    assert recalls, "Memory.aget should ask the block for recalled memories"
    assert "Europe/Istanbul" in "\n".join(str(m.content) for m in history)


def test_api_key_is_secret_and_env_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    block = BilincMemoryBlock(api_key="explicit-key")
    assert "explicit-key" not in repr(block)
    assert block.client.api_key == "explicit-key"
    monkeypatch.setenv("BILINC_API_KEY", "env-key")
    assert BilincMemoryBlock().client.api_key == "env-key"
