"""A LlamaIndex memory block backed by Bilinc agent memory."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from typing import Any, List, Optional

from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.bridge.pydantic import Field, PrivateAttr, SecretStr
from llama_index.core.memory.memory import BaseMemoryBlock

from bilinc import BilincError, CloudClient

MEMORY_TYPES = ("episodic", "procedural", "semantic", "working", "spatial")
MAX_QUERY_LENGTH = 4096

logger = logging.getLogger(__name__)


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _message_text(message: ChatMessage) -> str:
    return (message.content or "").strip()


class BilincMemoryBlock(BaseMemoryBlock[str]):
    """Long-term memory block that stores and recalls through Bilinc Cloud.

    Use it inside LlamaIndex's ``Memory``:

    - ``aput`` receives the messages that ``Memory`` flushes out of short-term
      memory and commits them as one episodic Bilinc memory per flush.
    - ``aget`` recalls the memories most relevant to the latest user message and
      returns them as text that ``Memory`` inserts into the prompt.

    The key comes from ``api_key``, else ``BILINC_API_KEY``, else the key saved by
    ``bilinc login``. A pre-built ``bilinc.CloudClient`` can be passed as ``client``.

    The session of a write comes from the ``session_id`` that ``Memory`` passes to
    ``aput``, else from this block's ``session_id`` field. Writes from different
    sessions get different keys even when their messages are the same.

    Bilinc failures (no key, rate limit, connection, validation) never break the
    agent's turn: they are logged as warnings, a read returns no memories and a
    write is skipped.
    """

    name: str = Field(default="bilinc_memory", description="The name of the memory block.")
    description: Optional[str] = Field(
        default="Relevant long-term memories recalled from Bilinc.",
    )
    api_key: Optional[SecretStr] = Field(default=None, exclude=True)
    base_url: Optional[str] = Field(default=None)
    key_prefix: str = Field(default="llamaindex.chat", description="Prefix for written keys.")
    write_memory_type: str = Field(default="episodic")
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    source: Optional[str] = Field(default="llama-index")
    recall_limit: int = Field(default=5, ge=1, le=100)
    profile: str = Field(default="balanced")
    memory_types: Optional[List[str]] = Field(default=None)
    write_enabled: bool = Field(default=True, description="Set False for a read-only block.")
    session_id: Optional[str] = Field(
        default=None,
        description="Session used for writes when Memory does not pass one.",
    )

    _client: Optional[CloudClient] = PrivateAttr(default=None)

    def __init__(self, client: Optional[CloudClient] = None, **data: Any) -> None:
        super().__init__(**data)
        self._client = client

    @property
    def client(self) -> CloudClient:
        if self._client is None:
            key = self.api_key.get_secret_value() if self.api_key else None
            self._client = CloudClient(api_key=key, base_url=self.base_url)
        return self._client

    # -- read ---------------------------------------------------------------

    @staticmethod
    def _query_from(messages: Optional[List[ChatMessage]]) -> str:
        for message in reversed(messages or []):
            if message.role == MessageRole.USER and _message_text(message):
                return _message_text(message)
        for message in reversed(messages or []):
            if _message_text(message):
                return _message_text(message)
        return ""

    def _recall(self, query: str) -> str:
        response = self.client.recall(
            query[:MAX_QUERY_LENGTH],
            profile=self.profile,
            limit=self.recall_limit,
            memory_types=list(self.memory_types) if self.memory_types else None,
        )
        items = response.get("results")
        if items is None:
            items = response.get("memories") or []
        lines = [
            f"- {item.get('key')}: {_text(item.get('value'))}"
            for item in items
            if isinstance(item, dict)
        ]
        return "\n".join(lines)

    async def _aget(self, messages: Optional[List[ChatMessage]] = None, **block_kwargs: Any) -> str:
        query = self._query_from(messages)
        if not query:
            return ""
        try:
            return await asyncio.to_thread(self._recall, query)
        except BilincError as exc:
            logger.warning("Bilinc recall failed; continuing without long-term memories: %s", exc)
            return ""

    # -- write --------------------------------------------------------------

    def _commit(self, messages: List[ChatMessage], session_id: Optional[str]) -> None:
        turns = [
            {"role": str(m.role.value), "content": _message_text(m)}
            for m in messages
            if _message_text(m)
        ]
        if not turns:
            return
        digest = hashlib.sha256(
            json.dumps([session_id, turns], ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        scope = f"{session_id}." if session_id else ""
        self.client.commit(
            f"{self.key_prefix}.{scope}{digest[:16]}",
            {"messages": turns},
            memory_type=self.write_memory_type,
            importance=self.importance,
            source=self.source,
            session_id=session_id,
            idempotency_key=f"llamaindex-{digest[:32]}",
        )

    def _session_for(self, messages: List[ChatMessage], session_id: Optional[str]) -> Optional[str]:
        if session_id:
            return session_id
        if self.session_id:
            return self.session_id
        # Older callers may have tagged the messages themselves.
        for message in messages:
            tagged = message.additional_kwargs.get("session_id")
            if tagged:
                return str(tagged)
        return None

    async def _write(self, messages: List[ChatMessage], session_id: Optional[str]) -> None:
        if not self.write_enabled or not messages:
            return
        try:
            await asyncio.to_thread(self._commit, messages, self._session_for(messages, session_id))
        except BilincError as exc:
            logger.warning("Bilinc commit failed; these messages were not saved: %s", exc)

    async def aput(
        self,
        messages: List[ChatMessage],
        from_short_term_memory: bool = False,
        session_id: Optional[str] = None,
    ) -> None:
        """Save flushed messages; the session comes from ``session_id`` or the block field."""
        if from_short_term_memory and not self.accept_short_term_memory:
            return
        await self._write(messages, session_id)

    async def _aput(self, messages: List[ChatMessage]) -> None:
        await self._write(messages, None)

    async def atruncate(self, content: str, tokens_to_truncate: int) -> Optional[str]:
        """Drop recalled lines from the end, using about four characters per token."""
        lines = content.splitlines()
        budget = len(content) - tokens_to_truncate * 4
        while lines and len("\n".join(lines)) > budget:
            lines.pop()
        return "\n".join(lines) or None
