"""Opt-in network example: python -m examples.openai_chat '你好'."""
import asyncio
import os
import sys
from contextlib import aclosing

import httpx

from agent_runtime import AgentRuntime, TextDelta
from agent_runtime.providers.openai import OpenAIChatModel


async def main(prompt: str) -> None:
    async with httpx.AsyncClient(
        base_url=os.environ.get("LLM_API_BASE", "https://api.openai.com/v1"),
        headers={"Authorization": f"Bearer {os.environ['LLM_API_KEY']}"},
        timeout=60,
    ) as client:
        runtime = AgentRuntime(OpenAIChatModel(client, os.environ["LLM_MODEL"]))
        async with aclosing(runtime.stream(prompt)) as stream:
            async for event in stream:
                if isinstance(event, TextDelta):
                    print(event.text, end="", flush=True)
        print()


if __name__ == "__main__":
    asyncio.run(main(" ".join(sys.argv[1:]) or "你好"))
