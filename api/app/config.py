# This program has been developed by students from the bachelor Computer Science at Utrecht
# University within the Software Project course.
# © Copyright Utrecht University (Department of Information and Computing Sciences)

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="forbid", env_ignore_empty=True)

    # Required — no defaults, so startup fails immediately if these are missing.
    REMOTE_NEO4J_URL: str
    REMOTE_NEO4J_USER: str
    REMOTE_NEO4J_PASS: str
    AI_SERVICE_URL: str

    CHAT_MODEL: str = "command-r:35b"
    CHAT_MAX_TOKENS: int = 2048
    # Must be >= CHAT_MAX_TOKENS + the size of the largest prompt we send.
    CHAT_CONTEXT_WINDOW: int = 32768

    EMBED_MODEL: str = "snowflake-arctic-embed2"
    # Must match the dimensionality of EMBED_MODEL; changing this after indexing requires rebuilding the vector index.
    EMBED_DIMENSIONS: int = 1024
    EMBED_NUM_GPU: int = 0

    LOGLEVEL: str = "INFO"
    CORS_ORIGINS: str = "http://localhost:5173,https://localhost:3000"
    OPENALEX_MAILTO: str = ""

    # Max Neo4j fulltext rows fetched before keyword filter and ranking (raw env).
    # Effective value is clamped in AutocompleteService: at least max(50, API limit), at most 2000.
    AUTOCOMPLETE_FULLTEXT_CANDIDATE_LIMIT: int = 300
    # Strong boost when normalized candidate equals the full normalized query.
    AUTOCOMPLETE_FULL_QUERY_EXACT_WEIGHT: float = 120.0
    # High boost when candidate starts with the full normalized query.
    AUTOCOMPLETE_FULL_QUERY_PREFIX_WEIGHT: float = 70.0
    # Moderate boost when full normalized query appears anywhere in candidate.
    AUTOCOMPLETE_FULL_QUERY_CONTAINS_WEIGHT: float = 25.0
    # Boost when candidate starts with the first query token.
    AUTOCOMPLETE_FIRST_TOKEN_PREFIX_WEIGHT: float = 20.0
    # Per-token boost for token starts at start/word-boundary position.
    AUTOCOMPLETE_KEYWORD_BOUNDARY_WEIGHT: float = 14.0
    # Per-token fallback boost for generic substring token matches.
    AUTOCOMPLETE_KEYWORD_CONTAINS_WEIGHT: float = 5.0
    # Slight preference for "Surname, Given" style display names.
    AUTOCOMPLETE_FORMAT_COMMA_WEIGHT: float = 1.5
    # Slight preference for multi-word names over single token values.
    AUTOCOMPLETE_FORMAT_SPACE_WEIGHT: float = 1.0
    # Small bonus for concise names (<=20 chars) to avoid noisy long labels.
    AUTOCOMPLETE_BREVITY_SHORT_WEIGHT: float = 2.0
    # Smaller bonus for medium names (<=40 chars).
    AUTOCOMPLETE_BREVITY_MEDIUM_WEIGHT: float = 1.0
    # Scales Lucene/Neo4j ftScore before adding it to other ranking signals.
    AUTOCOMPLETE_FT_SCORE_MULTIPLIER: float = 8.0

    @field_validator("LOGLEVEL")
    @classmethod
    def _validate_loglevel(cls, v: str) -> str:
        """Normalize and validate configured log level.

        Raises:
            ValueError: If the provided log level is not one of the supported values.
        """
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in valid:
            raise ValueError(f"LOGLEVEL must be one of {valid}, got {v!r}")
        return upper


settings = Settings()
