"""
Unified LLM provider factory.

Wraps three LangChain chat-model backends (Ollama, OpenAI, Anthropic) behind
a single interface so every other module stays provider-agnostic.  All
returned models are BaseChatModel-compatible and support streaming.
"""

from __future__ import annotations

import os

from langchain_core.language_models.chat_models import BaseChatModel


class LLMProvider:
    """
    Factory that constructs and validates a LangChain chat model.

    Attributes:
        provider: One of "ollama", "openai", "anthropic".
        model:    Provider-specific model name (e.g. "mistral", "gpt-4o").
    """

    SUPPORTED_PROVIDERS = ("ollama", "openai", "anthropic")

    def __init__(
        self,
        provider: str = "ollama",
        model: str = "mistral",
    ) -> None:
        """
        Args:
            provider: LLM backend to use.  Reads DEFAULT_PROVIDER from the
                      environment if not supplied at call time.
            model:    Model name passed directly to the backend.
                      Reads DEFAULT_MODEL from the environment if not supplied.
        """
        self.provider = provider.lower()
        self.model = model

        if self.provider not in self.SUPPORTED_PROVIDERS:
            raise ValueError(
                f"Unknown provider '{self.provider}'. "
                f"Choose from: {self.SUPPORTED_PROVIDERS}"
            )

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    def get_llm(self) -> BaseChatModel:
        """
        Construct and return the appropriate LangChain chat model.

        Temperature is set to 0 for all providers so answers are
        deterministic and grounded — critical for RAG use cases where
        hallucination should be minimised.

        Returns:
            A BaseChatModel instance ready to invoke or stream.

        Raises:
            ValueError: If self.provider is not a supported backend.
            ImportError: If the relevant langchain-* package is missing.
        """
        if self.provider == "ollama":
            from langchain_ollama import ChatOllama  # type: ignore

            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            return ChatOllama(
                model=self.model,
                base_url=base_url,
                temperature=0,
            )

        if self.provider == "openai":
            from langchain_openai import ChatOpenAI  # type: ignore

            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError(
                    "OPENAI_API_KEY is not set in the environment. "
                    "Add it to your .env file."
                )
            return ChatOpenAI(
                model=self.model,
                api_key=api_key,
                temperature=0,
                streaming=True,
            )

        if self.provider == "anthropic":
            from langchain_anthropic import ChatAnthropic  # type: ignore

            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError(
                    "ANTHROPIC_API_KEY is not set in the environment. "
                    "Add it to your .env file."
                )
            return ChatAnthropic(
                model=self.model,
                api_key=api_key,
                temperature=0,
                streaming=True,
            )

        # Unreachable — __init__ guards this, but keeps mypy happy.
        raise ValueError(f"Unknown provider: {self.provider}")

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    def validate_connection(self) -> tuple[bool, str]:
        """
        Send a minimal "hello" message to verify the LLM backend is reachable.

        This is intentionally cheap — a one-token request — so it can be
        called at startup without noticeably slowing down the CLI.

        Returns:
            Tuple of (success: bool, message: str).
            On success: (True, "Provider 'ollama' / model 'mistral' is reachable.")
            On failure: (False, "<exception text>")
        """
        try:
            llm = self.get_llm()
            # Use invoke rather than stream so we get a clean success/fail.
            llm.invoke("hello")
            return True, (
                f"Provider '{self.provider}' / model '{self.model}' is reachable."
            )
        except Exception as exc:  # noqa: BLE001
            return False, (
                f"Could not reach provider '{self.provider}' "
                f"(model='{self.model}'): {exc}"
            )
