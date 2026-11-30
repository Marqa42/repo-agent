from dataclasses import dataclass, field

from app.agent.schemas import LineRange, ToolExchange
from app.schemas.repository import RepositoryInfo


@dataclass
class AgentState:
    goal: str
    repository: RepositoryInfo
    history: list[ToolExchange] = field(default_factory=list)
    studied_files: set[str] = field(default_factory=set)
    observations: list[LineRange] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    iterations: int = 0

    def record(self, exchange: ToolExchange) -> None:
        self.history.append(exchange)
        result = exchange.result
        self.observations.extend(result.sources)
        self.studied_files.update(source.path for source in result.sources)
        if result.error:
            self.errors.append(result.error)
