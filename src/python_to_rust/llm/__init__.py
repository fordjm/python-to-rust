"""LLM models behind one ChatModel interface. The only package that knows vendors."""

from collections.abc import Mapping
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Literal, Protocol

from .catalog import (
    DEFAULT_CATALOG,
    CatalogError,
    check_protocols,
    key_env_vars,
    load_catalog,
)

__all__ = [
    "DEFAULT_CATALOG",
    "CatalogError",
    "ChatModel",
    "Completion",
    "FinishReason",
    "ModelError",
    "ModelRegistry",
    "ModelTimeout",
    "Prompt",
    "key_env_vars",
    "load_models",
]

FinishReason = Literal["stop", "length", "other"]


@dataclass(frozen=True)
class Prompt:
    system: str
    user: str


@dataclass(frozen=True)
class Completion:
    text: str | None
    finish: FinishReason
    # The provider's finish reason as received, for diagnostics. PortResult reports it.
    raw_finish: str | None = None


class ModelError(Exception):
    """A model call failed. str(error) is the original "<ExceptionType>: <message>"."""


class ModelTimeout(ModelError):
    """A model call timed out."""


class ChatModel(Protocol):
    id: str  # stable key shown in the UI
    max_tokens: int

    def complete(self, prompt: Prompt) -> Completion:
        """Ask the model once. Raises ModelTimeout or ModelError."""
        ...


@dataclass(frozen=True)
class ModelRegistry:
    """The models whose provider has an API key, in catalog order."""

    models: Mapping[str, ChatModel]

    @property
    def ids(self) -> list[str]:
        return list(self.models)

    def get(self, model_id: str) -> ChatModel | None:
        return self.models.get(model_id)


# Loaded after the types above exist, because adapters import them from this module.

_ADAPTERS = {"openai_chat": import_module(f"{__name__}.adapters.openai_chat")}


def load_models(
    catalog: Path = DEFAULT_CATALOG, *, load_env: bool = True
) -> ModelRegistry:
    """Build one client per provider and keep the models whose provider has a key.

    A .env file found from the working directory upward is loaded first
    (load_env=True); it takes precedence over variables already in the shell.
    """
    adapters = _ADAPTERS
    parsed = load_catalog(catalog)
    check_protocols(parsed, adapters.keys())
    if load_env:
        _load_dotenv_from_cwd()

    for config in parsed.models:
        adapters[parsed.providers[config.provider].protocol].validate_options(config)

    clients: dict[str, object] = {}
    for name, provider in parsed.providers.items():
        adapter = adapters[provider.protocol]
        try:
            clients[name] = adapter.build_client(provider)
        except adapter.MissingAPIKeyError:
            continue

    models: dict[str, ChatModel] = {}
    for config in parsed.models:
        if config.provider in clients:
            adapter = adapters[parsed.providers[config.provider].protocol]
            models[config.id] = adapter.OpenAIChatModel(
                config, clients[config.provider]
            )
    if not models:
        raise RuntimeError(
            "No model API key is configured. Set at least one of: "
            + ", ".join(key_env_vars(catalog))
        )
    return ModelRegistry(models)


def _load_dotenv_from_cwd() -> None:
    """Load .env from the working directory upward; .env beats stale environment variables."""
    from dotenv import find_dotenv, load_dotenv

    if env_path := find_dotenv(usecwd=True):
        load_dotenv(env_path, override=True)
