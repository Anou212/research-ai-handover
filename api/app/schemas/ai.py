# This program has been developed by students from the bachelor Computer Science at Utrecht
# University within the Software Project course.
# © Copyright Utrecht University (Department of Information and Computing Sciences)

from typing import TypedDict

from pydantic import BaseModel

from app.schemas.connections import EntityType


# TypedDicts are used for the LLM payload rather than Pydantic models because the payload
# is serialised directly by httpx (json=payload) and never needs validation on the way in.
class LLMMessage(TypedDict):
    role: str
    content: str


class LLMOptions(TypedDict):
    # num_predict: maximum tokens the model will generate in its reply.
    # num_ctx: total context window size (input + output tokens combined).
    num_predict: int
    num_ctx: int


class LLMPayload(TypedDict):
    model: str
    messages: list[LLMMessage]
    stream: bool
    options: LLMOptions


# EntityRef is sent by the frontend in the pipeline request body.
# It carries just enough information to identify the entity and seed the LLM context —
# the full graph data is fetched server-side using the id.
class EntityRef(BaseModel):
    id: str
    type: EntityType
    # label is the human-readable display name, used only in the LLM system prompt.
    label: str

    def context_text(self) -> str:
        """One-line entity description prepended to every LLM system prompt."""
        return f"The following user query is related to a {self.type} named '{self.label}'."


class PipelineRequest(BaseModel):
    entity: EntityRef
    language: str = "en"
