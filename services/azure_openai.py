"""
services/azure_openai.py

Reusable Azure OpenAI service layer.
Provides chat completion and embedding methods used by all agents.
"""

import logging
import os
from typing import Optional

from dotenv import load_dotenv
from openai import AzureOpenAI, APIError, APIConnectionError, RateLimitError

# Load .env from the project root (one level up from services/)
load_dotenv()

logger = logging.getLogger(__name__)


class AzureOpenAIService:
    """
    Central service that wraps the Azure OpenAI client.

    All agents use a shared instance of this class to interact with
    Azure OpenAI so that connection setup, error handling, and logging
    are consistent across the application.
    """

    def __init__(self) -> None:
        self.endpoint: str = os.getenv("AZURE_OPENAI_ENDPOINT", "")
        self.api_key: str = os.getenv("AZURE_OPENAI_API_KEY", "")
        self.api_version: str = os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")
        self.chat_deployment: str = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "")
        self.embedding_deployment: str = os.getenv(
            "AZURE_OPENAI_EMBEDDING_DEPLOYMENT", ""
        )

        if not self.endpoint or not self.api_key:
            logger.warning(
                "AZURE_OPENAI_ENDPOINT or AZURE_OPENAI_API_KEY is not set. "
                "Requests to Azure OpenAI will fail until these are configured."
            )

        self._client: Optional[AzureOpenAI] = None
        self._init_client()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _init_client(self) -> None:
        """Initialise the AzureOpenAI client. Called once at startup."""
        try:
            self._client = AzureOpenAI(
                azure_endpoint=self.endpoint,
                api_key=self.api_key,
                api_version=self.api_version,
            )
            logger.info("AzureOpenAI client initialised successfully.")
        except Exception as exc:
            logger.error("Failed to initialise AzureOpenAI client: %s", exc)
            self._client = None

    def _ensure_client(self) -> AzureOpenAI:
        """Return a valid client or raise a RuntimeError."""
        if self._client is None:
            raise RuntimeError(
                "AzureOpenAI client is not initialised. "
                "Check AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY."
            )
        return self._client

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def chat_completion(
        self,
        prompt: str,
        system_prompt: str = "You are a helpful customer support assistant.",
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        """
        Send a user prompt to the Azure OpenAI chat endpoint and return
        the assistant's reply as a plain string.

        Args:
            prompt:         The user message.
            system_prompt:  Optional system-level instruction for the model.
            temperature:    Sampling temperature (lower = more deterministic).
            max_tokens:     Maximum tokens in the completion.

        Returns:
            The text of the first choice returned by the model.

        Raises:
            RuntimeError: When the client is not initialised.
            Various openai exceptions bubbled up after logging.
        """
        client = self._ensure_client()

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

        logger.debug(
            "Sending chat completion request to deployment '%s'.",
            self.chat_deployment,
        )

        try:
            response = client.chat.completions.create(
                model=self.chat_deployment,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = response.choices[0].message.content or ""
            logger.debug("Chat completion received (%d chars).", len(content))
            return content.strip()

        except RateLimitError as exc:
            logger.error("Azure OpenAI rate limit exceeded: %s", exc)
            raise
        except APIConnectionError as exc:
            logger.error("Azure OpenAI connection error: %s", exc)
            raise
        except APIError as exc:
            logger.error("Azure OpenAI API error (status %s): %s", exc.status_code, exc)
            raise
        except Exception as exc:
            logger.error("Unexpected error during chat completion: %s", exc)
            raise

    def get_embedding(self, text: str, dimensions: Optional[int] = None) -> list:
        """
        Generate a vector embedding for the given text using the configured
        Azure OpenAI embedding deployment.

        Args:
            text: The input text to embed.
            dimensions: Optional number of dimensions the resulting output embeddings should have.

        Returns:
            A list of floats representing the embedding vector.

        Raises:
            RuntimeError: When the client is not initialised.
            Various openai exceptions bubbled up after logging.
        """
        client = self._ensure_client()

        # Replace newlines — recommended by OpenAI for better embedding quality
        clean_text = text.replace("\n", " ")

        logger.debug(
            "Requesting embedding from deployment '%s' with dimensions %s.",
            self.embedding_deployment, dimensions
        )

        try:
            kwargs = {
                "model": self.embedding_deployment,
                "input": clean_text,
            }
            if dimensions is not None:
                kwargs["dimensions"] = dimensions

            response = client.embeddings.create(**kwargs)
            embedding = response.data[0].embedding
            logger.debug(
                "Embedding received (dimension: %d).", len(embedding)
            )
            return embedding

        except RateLimitError as exc:
            logger.error("Azure OpenAI rate limit exceeded (embedding): %s", exc)
            raise
        except APIConnectionError as exc:
            logger.error("Azure OpenAI connection error (embedding): %s", exc)
            raise
        except APIError as exc:
            logger.error(
                "Azure OpenAI API error during embedding (status %s): %s",
                exc.status_code,
                exc,
            )
            raise
        except Exception as exc:
            logger.error("Unexpected error during embedding: %s", exc)
            raise
