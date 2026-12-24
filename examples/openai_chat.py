"""Opt-in network example: python -m examples.openai_chat '你好'."""
import asyncio
import sys
from contextlib import aclosing

import httpx

from agent_runtime import AgentRuntime, TextDelta
from agent_runtime.providers.openai import OpenAIChatModel
from apps.shared import Settings


async def main(prompt: str) -> None:
    settings = Settings.load()
    if not settings.model:
        raise SystemExit("Configure agent.toml or set LLM_MODEL and LLM_API_KEY.")
    async with httpx.AsyncClient(
        base_url=settings.api_base,
        headers={"Authorization": f"Bearer {settings.api_key}"},
        timeout=settings.timeout,
    ) as client:
        runtime = AgentRuntime(OpenAIChatModel(client, settings.model))
        async with aclosing(runtime.stream(prompt)) as stream:
            async for event in stream:
                if isinstance(event, TextDelta):
                    print(event.text, end="", flush=True)
        print()


if __name__ == "__main__":
    asyncio.run(main(" ".join(sys.argv[1:]) or "你好"))
