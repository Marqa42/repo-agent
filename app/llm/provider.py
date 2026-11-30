from typing import Protocol

from app.agent.schemas import AgentRequest, AgentTurn
from app.llm.models import LLMRequest, LLMResponse


class LLMProvider(Protocol):
    async def analyze(self, request: LLMRequest) -> LLMResponse: ...


class AgentLLMProvider(LLMProvider, Protocol):
    async def agent_turn(self, request: AgentRequest) -> AgentTurn: ...
