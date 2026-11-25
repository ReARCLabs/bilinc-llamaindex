"""Chat with a LlamaIndex agent whose long-term memory lives in Bilinc.

Needs: pip install llama-index-memory-bilinc llama-index-llms-anthropic
Env: ANTHROPIC_API_KEY and BILINC_API_KEY.
"""

import asyncio

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.memory import Memory
from llama_index.llms.anthropic import Anthropic

from llama_index.memory.bilinc import BilincMemoryBlock


async def main() -> None:
    memory = Memory.from_defaults(
        session_id="example-user",
        token_limit=4000,
        memory_blocks=[BilincMemoryBlock(key_prefix="example.chat")],
    )
    agent = FunctionAgent(tools=[], llm=Anthropic(model="claude-sonnet-5-5"))
    while True:
        text = input("you> ").strip()
        if not text:
            break
        print("agent>", await agent.run(text, memory=memory))


if __name__ == "__main__":
    asyncio.run(main())
