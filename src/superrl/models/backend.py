from __future__ import annotations

import os

from agents.models.interface import Model
from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
from openai import AsyncOpenAI

from superrl.runtime.settings import load_project_dotenv

_clients: list[AsyncOpenAI] = []


async def close_model_clients() -> None:
    clients, _clients[:] = list(_clients), []
    for client in clients:
        await client.close()


def build_chat_completions_model(model: str | Model | None) -> Model | None:
    """Use the same compatible client for remote and local inference."""
    if model is None or not isinstance(model, str):
        return model
    load_project_dotenv()
    client = AsyncOpenAI(
        api_key=os.getenv("OPENAI_API_KEY") or "local",
        base_url=os.getenv("OPENAI_BASE_URL") or None,
    )
    _clients.append(client)
    return OpenAIChatCompletionsModel(model=model, openai_client=client)


def resolve_model(explicit: str | None = None) -> str:
    load_project_dotenv()
    value = explicit or os.environ.get("SUPERRL_MODEL")
    if not value or not value.strip():
        raise ValueError("Set model in the experiment config, --model, or SUPERRL_MODEL")
    return value.strip()
