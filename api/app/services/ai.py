# This program has been developed by students from the bachelor Computer Science at Utrecht
# University within the Software Project course.
# © Copyright Utrecht University (Department of Information and Computing Sciences)

import logging
from typing import TypedDict

import httpx
from fastapi.responses import StreamingResponse

from app.config import settings
from app.dependencies import HttpClientDep, PublicationsRepoDep
from app.exceptions import AIServiceConnectionError, AIServiceResponseError
from app.schemas.ai import EntityRef, LLMPayload
from app.services.interfaces import AbstractAIService
from app.utils.streaming import stream_llm_response

log = logging.getLogger(__name__)


class SimilarPublication(TypedDict):
    doi: str
    title: str | None
    year: int | None
    category: str | None
    abstract: str | None


# Constructs the payload sent to the Ollama /api/chat endpoint.
# num_ctx must be large enough to hold the full system prompt + context + reply;
# num_predict caps the reply length to avoid runaway generation.
def build_llm_payload(
    system_prompt: str,
    user_prompt: str,
    num_predict: int | None = None,
) -> LLMPayload:
    """Construct the streamed chat payload expected by the Ollama chat API."""
    return {
        "model": settings.CHAT_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": True,
        "options": {
            "num_predict": num_predict or settings.CHAT_MAX_TOKENS,
            "num_ctx": settings.CHAT_CONTEXT_WINDOW,
        },
    }


class AIService(AbstractAIService):
    def __init__(self, publications: PublicationsRepoDep, http_client: HttpClientDep):
        self.publications = publications
        self.http_client = http_client

    async def embed(self, text: str) -> list[float]:
        """Generate an embedding vector for input text via the AI service.

        Raises:
            AIServiceConnectionError: If the AI service cannot be reached.
            AIServiceResponseError: If the AI service returns an error or empty embeddings.
        """
        result = await self._post(
            f"{settings.AI_SERVICE_URL}/api/embed",
            {"input": text, "model": settings.EMBED_MODEL, "options": {"num_gpu": settings.EMBED_NUM_GPU}},
        )
        # The Ollama embed API returns {"embeddings": [[float, ...]]}. An empty or missing
        # inner list means the model failed silently, which we surface as a hard error.
        embeddings = result.get("embeddings")
        if not embeddings or not embeddings[0]:
            raise AIServiceResponseError("AI service returned empty embeddings.")
        return embeddings[0]

    # Two-step retrieval: embed the prompt text, then use the vector to find the most
    # semantically similar publications in Neo4j. The entity scopes the search so only
    # publications linked to this person or organisation are returned.
    async def get_similar_publications(self, prompt: str, entity: EntityRef, top_k: int) -> list[SimilarPublication]:
        """Embed the prompt and return vector-similar publications for the entity.

        Raises:
            AIServiceConnectionError: If embedding request cannot reach the AI service.
            AIServiceResponseError: If embedding response is invalid or non-successful.
            PublicationsError: If vector lookup in Neo4j fails.
        """
        embedding = await self.embed(prompt)
        return self.publications.find_similar_by_vector(embedding, entity, top_k)

    # streaming_chat does not await anything — it returns a StreamingResponse immediately
    # and lets FastAPI drive the async generator inside it.
    def streaming_chat(self, payload: LLMPayload) -> StreamingResponse:
        """Return a streaming chat response wrapper for FastAPI to consume."""
        return stream_llm_response(self.http_client, payload)

    async def _post(self, url: str, params: dict) -> dict:
        """Execute an AI-service POST request and normalize HTTP/client failures.

        Raises:
            AIServiceConnectionError: If the request fails before receiving a response.
            AIServiceResponseError: If the service responds with a non-2xx status.
        """
        try:
            resp = await self.http_client.post(url, json=params, timeout=60.0)
            resp.raise_for_status()
            return resp.json()
        except httpx.RequestError as exc:
            # RequestError covers DNS failures, connection refused, timeouts, etc.
            raise AIServiceConnectionError(f"Error connecting to AI service: {exc}") from exc
        except httpx.HTTPStatusError as exc:
            # HTTPStatusError means we got a response but with a 4xx/5xx status code.
            log.error("AI service error (status %d): %s", exc.response.status_code, exc.response.text)
            raise AIServiceResponseError("AI service returned an error.") from exc
