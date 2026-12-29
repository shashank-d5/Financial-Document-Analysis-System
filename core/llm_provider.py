"""Modular LLM provider abstraction supporting Groq and OpenAI-compatible APIs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from config.settings import Settings
from utils.logger import get_logger

logger = get_logger(__name__)


class LLMUnavailableError(RuntimeError):
    """Raised when an LLM call is attempted without valid configured credentials."""


class BaseLLMProvider(ABC):
    """Abstract interface for configurable LLM providers."""

    provider_name: str
    model_name: str

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if credentials and dependencies are ready."""

    @abstractmethod
    def get_chat_model(self) -> BaseChatModel:
        """Return a LangChain BaseChatModel instance."""

    @abstractmethod
    def status_message(self) -> str:
        """Return a concise human-readable configuration status."""


class GroqLLMProvider(BaseLLMProvider):
    """Groq API LLM provider via langchain-groq."""

    provider_name = "Groq"

    def __init__(
        self,
        api_key: str,
        model_name: str = "llama-3.3-70b-versatile",
        temperature: float = 0.1,
        max_tokens: int = 1536,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client: BaseChatModel | None = None

    def is_available(self) -> bool:
        return bool(self.api_key)

    def get_chat_model(self) -> BaseChatModel:
        if not self.is_available():
            raise LLMUnavailableError(
                "GROQ_API_KEY is not configured. Set GROQ_API_KEY in your .env file to enable generative QA."
            )
        if self._client is None:
            try:
                from langchain_groq import ChatGroq

                self._client = ChatGroq(
                    api_key=self.api_key,
                    model=self.model_name,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
            except ImportError as exc:
                raise LLMUnavailableError(
                    "langchain-groq is not installed. Run: pip install langchain-groq"
                ) from exc
        return self._client

    def status_message(self) -> str:
        if self.is_available():
            return f"Connected: Groq ({self.model_name})"
        return "Groq API key missing — set GROQ_API_KEY in .env to enable generative QA & LLM extraction."


class OpenAICompatibleLLMProvider(BaseLLMProvider):
    """OpenAI or OpenAI-compatible endpoint provider via langchain-openai."""

    provider_name = "OpenAI-Compatible"

    def __init__(
        self,
        api_key: str,
        model_name: str = "gpt-4o-mini",
        base_url: str = "",
        temperature: float = 0.1,
        max_tokens: int = 1536,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.model_name = model_name
        self.base_url = (base_url or "").strip() or None
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client: BaseChatModel | None = None

    def is_available(self) -> bool:
        return bool(self.api_key)

    def get_chat_model(self) -> BaseChatModel:
        if not self.is_available():
            raise LLMUnavailableError(
                "OPENAI_API_KEY is not configured. Set OPENAI_API_KEY in your .env file."
            )
        if self._client is None:
            try:
                from langchain_openai import ChatOpenAI

                kwargs: dict[str, Any] = {
                    "api_key": self.api_key,
                    "model": self.model_name,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                }
                if self.base_url:
                    kwargs["base_url"] = self.base_url
                self._client = ChatOpenAI(**kwargs)
            except ImportError as exc:
                raise LLMUnavailableError(
                    "langchain-openai is not installed. Run: pip install langchain-openai"
                ) from exc
        return self._client

    def status_message(self) -> str:
        if self.is_available():
            endpoint = self.base_url or "default OpenAI API"
            return f"Connected: {self.provider_name} ({self.model_name} via {endpoint})"
        return "OPENAI_API_KEY missing — set OPENAI_API_KEY in .env to enable generative QA & LLM extraction."


class NullLLMProvider(BaseLLMProvider):
    """Graceful fallback provider used when no API credentials are available."""

    provider_name = "None"
    model_name = "unavailable"

    def __init__(self, reason: str = "No LLM API key configured.") -> None:
        self._reason = reason

    def is_available(self) -> bool:
        return False

    def get_chat_model(self) -> BaseChatModel:
        raise LLMUnavailableError(self._reason)

    def status_message(self) -> str:
        return self._reason


def create_llm_provider(settings: Settings) -> BaseLLMProvider:
    """Factory that selects the best configured LLM provider from Settings."""
    provider = settings.llm_provider.lower()

    if provider == "groq":
        if settings.groq_api_key:
            return GroqLLMProvider(
                api_key=settings.groq_api_key,
                model_name=settings.groq_model,
                temperature=settings.llm_temperature,
                max_tokens=settings.llm_max_tokens,
            )
        # Fallback if user provided OpenAI key instead
        if settings.openai_api_key:
            logger.info("GROQ_API_KEY not set; falling back to OpenAI-compatible provider.")
            return OpenAICompatibleLLMProvider(
                api_key=settings.openai_api_key,
                model_name=settings.openai_model,
                base_url=settings.openai_base_url,
                temperature=settings.llm_temperature,
                max_tokens=settings.llm_max_tokens,
            )
        return GroqLLMProvider(api_key="", model_name=settings.groq_model)

    if provider in {"openai", "openai_compatible", "openai-compatible"}:
        return OpenAICompatibleLLMProvider(
            api_key=settings.openai_api_key,
            model_name=settings.openai_model,
            base_url=settings.openai_base_url,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )

    return NullLLMProvider(
        reason=(
            f"Unsupported LLM_PROVIDER='{settings.llm_provider}'. "
            "Use 'groq' or 'openai_compatible' in your .env file."
        )
    )
