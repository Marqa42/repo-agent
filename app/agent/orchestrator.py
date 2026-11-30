import asyncio
import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic

from fastapi.concurrency import run_in_threadpool
from pydantic import JsonValue, ValidationError

from app.agent.prompts import GOAL, INSTRUCTIONS
from app.agent.registry import SECRET, ToolRegistry
from app.agent.schemas import AgentRequest, AgentTurn
from app.agent.state import AgentState
from app.core.config import Settings
from app.core.scan_limits import ScanTimedOut, remaining_time
from app.llm.errors import LLMError, LLMErrorKind
from app.llm.provider import AgentLLMProvider
from app.schemas.analysis import ProjectAnalysis, RepositoryAnalysisResult
from app.schemas.repository import RepositoryRequest, RepositoryScanResult
from app.services.repository_scan import scan_checkout
from app.tools.git_repository import check_clone_time, prepare_repository


class AgentLimitExceeded(Exception):
    pass


def json_size(value: JsonValue) -> int:
    return len(
        json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )


async def run_local[T](
    function: Callable[[], T], on_cancel: Callable[[], None] | None = None
) -> T:
    # The directory must outlive its worker even if the awaiting task is cancelled.
    worker = asyncio.create_task(run_in_threadpool(function))
    cancellation = None
    while not worker.done():
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError as error:
            cancellation = error
            if on_cancel is not None:
                on_cancel()
        except Exception:
            break
    if cancellation is not None:
        if not worker.cancelled():
            worker.exception()
        raise cancellation
    return worker.result()


def validate_analysis(
    analysis: ProjectAnalysis, state: AgentState, scan: RepositoryScanResult
) -> ProjectAnalysis:
    ids: set[int] = set()
    for evidence in analysis.evidence:
        if (
            evidence.id < 1
            or evidence.id in ids
            or evidence.path is None
            or evidence.start_line is None
            or evidence.end_line is None
            or not any(
                source.path == evidence.path
                and source.start_line
                <= evidence.start_line
                <= evidence.end_line
                <= source.end_line
                for source in state.observations
            )
        ):
            raise LLMError(LLMErrorKind.INVALID_RESPONSE)
        ids.add(evidence.id)
    if any(
        not item.evidence_ids or not set(item.evidence_ids) <= ids
        for item in analysis.possible_features
    ):
        raise LLMError(LLMErrorKind.INVALID_RESPONSE)
    if not ids and (
        analysis.description
        or analysis.purpose
        or analysis.architecture_summary
        or analysis.detected_technologies
    ):
        raise LLMError(LLMErrorKind.INVALID_RESPONSE)
    return analysis.model_copy(
        update={
            "project_name": scan.repository.name,
            "languages": sorted(scan.languages),
        }
    )


async def run_agent(
    root: Path,
    scan: RepositoryScanResult,
    provider: AgentLLMProvider,
    settings: Settings,
    deadline: float,
) -> ProjectAnalysis:
    state = AgentState(goal=GOAL, repository=scan.repository)
    registry = await run_local(partial(ToolRegistry, root, scan, deadline))
    metadata = state.repository.model_dump(mode="json")
    initial_data = {
        "goal": state.goal,
        "repository": {
            key: value for key, value in metadata.items() if not SECRET.search(value)
        },
        "file_count": scan.file_count,
        "languages": scan.languages,
    }
    messages: list[dict[str, JsonValue]] = [
        {"role": "user", "content": json.dumps(initial_data, ensure_ascii=False)}
    ]
    consumed = 0
    call_ids: set[str] = set()
    for iteration in range(settings.agent_max_iterations):
        remaining_time(deadline)
        state.iterations = iteration + 1
        turn_bytes = json_size(
            {
                "instructions": INSTRUCTIONS,
                "input": messages,
                "tools": registry.definitions,
            }
        )

        def charge(turn_bytes: int = turn_bytes) -> None:
            nonlocal consumed
            if consumed + turn_bytes > settings.agent_max_context_bytes:
                raise AgentLimitExceeded("Agent context byte limit reached")
            consumed += turn_bytes

        charge()
        try:
            turn = AgentTurn.model_validate(
                await provider.agent_turn(
                    AgentRequest(
                        INSTRUCTIONS, list(messages), registry.definitions, charge
                    )
                )
            )
        except ValidationError:
            raise LLMError(LLMErrorKind.INVALID_RESPONSE) from None
        remaining_time(deadline)
        if turn.analysis is not None and not turn.calls:
            return validate_analysis(turn.analysis, state, scan)
        if not turn.calls or turn.analysis is not None:
            raise LLMError(LLMErrorKind.INVALID_RESPONSE)
        if len(state.history) + len(turn.calls) > settings.agent_max_tool_calls:
            raise AgentLimitExceeded("Agent tool call limit reached")
        if state.iterations == settings.agent_max_iterations:
            raise AgentLimitExceeded("Agent iteration limit reached")
        ids = {call.call_id for call in turn.calls}
        if ids & call_ids or len(ids) != len(turn.calls):
            raise LLMError(LLMErrorKind.INVALID_RESPONSE)
        call_ids.update(ids)
        outputs = []
        for call in turn.calls:
            # Invalid or secret-looking arguments must not be replayed to OpenAI.
            if SECRET.search(call.call_id) or SECRET.search(call.name):
                raise LLMError(LLMErrorKind.INVALID_RESPONSE)
            exchange = await run_local(
                partial(registry.execute, call, settings.agent_max_result_bytes)
            )
            state.record(exchange)
            messages.append(
                {
                    "type": "function_call",
                    "call_id": call.call_id,
                    "name": call.name,
                    "arguments": exchange.call.arguments,
                }
            )
            outputs.append(
                {
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": exchange.result.model_dump_json(),
                }
            )
        messages.extend(outputs)

    raise AgentLimitExceeded("Agent iteration limit reached")


async def analyze_with_agent(
    request: RepositoryRequest, provider: AgentLLMProvider, settings: Settings
) -> RepositoryAnalysisResult:
    deadline = monotonic() + settings.agent_timeout_seconds
    scan_deadline = min(deadline, monotonic() + settings.scan_timeout_seconds)
    directory = TemporaryDirectory(prefix="repoagent-")
    root = Path(directory.name) / "repository"
    cancelled = Event()

    def prepare() -> RepositoryScanResult:
        commit = prepare_repository(
            request.url, root, settings.scan_max_bytes, scan_deadline, cancel=cancelled
        )
        return scan_checkout(
            request,
            root,
            commit,
            settings.scan_max_files,
            scan_deadline,
            check_cancel=partial(check_clone_time, scan_deadline, cancelled),
        )

    try:
        async with asyncio.timeout(remaining_time(deadline)):
            scan = await run_local(prepare, cancelled.set)
            analysis = await run_agent(root, scan, provider, settings, deadline)
    except TimeoutError:
        raise ScanTimedOut("Agent time limit reached") from None
    finally:
        await run_local(directory.cleanup)

    return RepositoryAnalysisResult(repository=scan.repository, analysis=analysis)
