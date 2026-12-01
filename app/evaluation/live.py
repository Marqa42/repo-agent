"""Opt-in integration run. Importing this module never starts network requests."""

import argparse
import asyncio
import json
from decimal import Decimal, InvalidOperation
from io import BytesIO
from pathlib import Path
from time import monotonic

import httpx
from pptx import Presentation
from pydantic import ValidationError

from app.core.config import Settings
from app.llm.openai_provider import OpenAIProvider
from app.schemas.repository import RepositoryRequest
from app.services.source_links import COMMIT_HASH

PPTX_MIME = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
ROUTES = (
    "scan",
    "agent/analyze",
    "documentation",
    "presentations/investor",
    "presentations/expert",
    "presentations/investor/pptx",
    "presentations/expert/pptx",
)


class BudgetStopped(Exception):
    pass


class Budget:
    def __init__(
        self,
        maximum: int,
        budget: Decimal,
        input_rate: Decimal,
        output_rate: Decimal,
    ) -> None:
        self.maximum = maximum
        self.budget = budget
        self.input_rate = input_rate
        self.output_rate = output_rate
        self.reserved = Decimal(0)
        self.requests = 0
        self.usage_responses = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.blocked: str | None = None
        self.models: set[str] = set()
        self.pending_tool_calls: set[str] = set()
        self.tool_calls = 0
        self.successful_tool_outputs = 0

    def price(self, input_tokens: int, output_tokens: int) -> Decimal:
        return (
            input_tokens * self.input_rate + output_tokens * self.output_rate
        ) / 1_000_000

    def stop(self, reason: str) -> None:
        self.blocked = reason
        raise BudgetStopped(reason)

    async def before_request(self, request: httpx.Request) -> None:
        if (
            request.method != "POST"
            or str(request.url) != "https://api.openai.com/v1/responses"
        ):
            self.stop("unexpected OpenAI destination")
        if self.requests >= self.maximum:
            self.stop("OpenAI request limit reached")

        payload = json.loads(request.content)
        ceiling = payload.get("max_output_tokens")
        if (
            type(ceiling) is not int
            or not 1 <= ceiling <= 600
            or payload.get("store") is not False
        ):
            self.stop("unexpected OpenAI request options")
        # Reserve a byte-based estimate for the entire transmitted input and
        # an allowance for protocol/model framing. It is not a billing quote.
        estimated = self.price(len(request.content) + 1024, ceiling)
        if self.reserved + estimated > self.budget:
            self.stop("estimated budget exhausted")
        self.reserved += estimated
        self.requests += 1

    async def after_response(self, response: httpx.Response) -> None:
        if not response.is_success:
            return
        await response.aread()
        try:
            data = response.json()
            usage = data.get("usage") if isinstance(data, dict) else None
        except ValueError:
            return
        if isinstance(data, dict):
            model = data.get("model")
            if isinstance(model, str):
                self.models.add(model)
            self.record_tool_exchange(response.request, data.get("output"))
        if not isinstance(usage, dict):
            return
        input_tokens = usage.get("input_tokens")
        output_tokens = usage.get("output_tokens")
        if (
            type(input_tokens) is int
            and type(output_tokens) is int
            and min(input_tokens, output_tokens) >= 0
        ):
            self.usage_responses += 1
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens

    def record_tool_exchange(self, request: httpx.Request, outputs: object) -> None:
        try:
            payload = json.loads(request.content)
        except (ValueError, httpx.RequestNotRead):
            return
        inputs = payload.get("input") if isinstance(payload, dict) else None
        if isinstance(inputs, list):
            for item in inputs:
                if (
                    not isinstance(item, dict)
                    or item.get("type") != "function_call_output"
                ):
                    continue
                call_id = item.get("call_id")
                if (
                    not isinstance(call_id, str)
                    or call_id not in self.pending_tool_calls
                ):
                    continue
                output = item.get("output")
                if not isinstance(output, str):
                    continue
                try:
                    result = json.loads(output)
                except ValueError:
                    continue
                self.pending_tool_calls.remove(call_id)
                if isinstance(result, dict) and result.get("status") == "ok":
                    self.successful_tool_outputs += 1
        if isinstance(outputs, list):
            for item in outputs:
                if isinstance(item, dict) and item.get("type") == "function_call":
                    call_id = item.get("call_id")
                    if isinstance(call_id, str):
                        self.pending_tool_calls.add(call_id)
                        self.tool_calls += 1

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            follow_redirects=False,
            event_hooks={
                "request": [self.before_request],
                "response": [self.after_response],
            },
        )

    def report(self) -> dict[str, object]:
        observed = self.price(self.input_tokens, self.output_tokens)
        complete = self.requests > 0 and self.usage_responses == self.requests
        return {
            "requests_sent": self.requests,
            "responses_with_usage": self.usage_responses,
            "reported_models": sorted(self.models),
            "function_calls": self.tool_calls,
            "successful_tool_outputs": self.successful_tool_outputs,
            "observed_input_tokens": self.input_tokens
            if self.usage_responses
            else None,
            "observed_output_tokens": self.output_tokens
            if self.usage_responses
            else None,
            "reported_usage_cost_usd": str(observed) if self.usage_responses else None,
            "estimated_total_cost_usd": str(observed) if complete else None,
            "reserved_estimate_usd": str(self.reserved),
            "blocked": self.blocked,
        }


async def run(
    repository: RepositoryRequest,
    settings: Settings,
    budget: Budget,
    seconds: int,
    artifacts: Path | None = None,
) -> tuple[dict[str, object], bool]:
    from app.main import create_app

    key = settings.openai_api_key
    if key is None or not key.get_secret_value().strip():
        return {"status": "skipped", "reason": "OPENAI_API_KEY unavailable"}, True
    settings = settings.model_copy(
        update={
            "scan_timeout_seconds": min(settings.scan_timeout_seconds, seconds, 30),
            "agent_timeout_seconds": min(settings.agent_timeout_seconds, seconds, 60),
            "api_requests_per_minute": max(
                settings.api_requests_per_minute, len(ROUTES)
            ),
        }
    )
    provider = OpenAIProvider(
        key,
        settings.llm_model,
        min(settings.llm_timeout, 30),
        min(settings.llm_max_output_tokens, 600),
        0,
        client_factory=budget.client,
    )
    app = create_app(settings, provider_factory=lambda _: provider)
    operations: list[dict[str, object]] = []
    status = "completed"
    failure_type: str | None = None
    operation = ROUTES[0]
    commit: str | None = None
    try:
        if artifacts is not None:
            artifacts.mkdir()
        async with asyncio.timeout(seconds):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://evaluation.local",
            ) as client:
                for operation in ROUTES:
                    started = monotonic()
                    prior_tool_outputs = budget.successful_tool_outputs
                    response = await client.post(
                        f"/api/v1/repositories/{operation}",
                        json=repository.model_dump(),
                    )
                    entry: dict[str, object] = {
                        "route": operation,
                        "http_status": response.status_code,
                        "elapsed_seconds": monotonic() - started,
                    }
                    operations.append(entry)
                    if response.status_code != 200:
                        status = "failed"
                        break
                    if operation.endswith("/pptx"):
                        if response.headers.get("content-type") != PPTX_MIME:
                            raise ValueError("Unexpected PPTX media type")
                        deck = Presentation(BytesIO(response.content))
                        slides = len(deck.slides)
                        links = [
                            run.hyperlink.address
                            for slide in deck.slides
                            for shape in slide.shapes
                            if shape.has_text_frame
                            for paragraph in shape.text_frame.paragraphs
                            for run in paragraph.runs
                            if run.hyperlink.address
                        ]
                        prefix = f"{repository.url.removesuffix('.git')}/blob/{commit}/"
                        if any(not link.startswith(prefix) for link in links):
                            raise ValueError(
                                "PPTX source links do not match the scan commit"
                            )
                        entry["source_links"] = len(links)
                        entry["slides"] = slides
                        if not 1 <= slides <= 8:
                            raise ValueError("Unexpected slide count")
                    else:
                        payload = response.json()
                        artifact_commit = payload["repository"]["commit_hash"]
                        if not COMMIT_HASH.fullmatch(artifact_commit):
                            raise ValueError("Invalid commit hash")
                        if commit is not None and artifact_commit != commit:
                            raise ValueError(
                                "Repository revision changed during the run"
                            )
                        commit = artifact_commit
                        entry["commit"] = commit
                        if operation == "scan":
                            entry["files"] = len(payload["files"])
                        elif operation == "agent/analyze":
                            entry["evidence"] = len(payload["analysis"]["evidence"])
                            exchanges = (
                                budget.successful_tool_outputs - prior_tool_outputs
                            )
                            entry["successful_tool_outputs"] = exchanges
                            if not exchanges:
                                status = "failed"
                                failure_type = "NoSuccessfulToolExchange"
                                break
                        elif operation == "documentation":
                            entry["sources"] = len(payload["sources"])
                            if not payload["markdown"].strip():
                                raise ValueError("Empty documentation")
                        else:
                            slides = len(payload["presentation"]["slides"])
                            if not 1 <= slides <= 8:
                                raise ValueError("Unexpected slide count")
                            entry["slides"] = slides
                    if artifacts is not None:
                        stem = operation.removesuffix("/pptx").replace("/", "-")
                        suffix = ".pptx" if operation.endswith("/pptx") else ".json"
                        (artifacts / f"{stem}{suffix}").write_bytes(response.content)
    except TimeoutError:
        status = "timeout"
    except Exception as error:
        # Preserve diagnostics without dumping provider or repository content.
        status = "failed"
        failure_type = type(error).__name__

    return {
        "status": status,
        "last_route": operation,
        "model": settings.llm_model,
        "operations": operations,
        "failure_type": failure_type,
        "openai": budget.report(),
    }, status == "completed"


def positive_decimal(value: str) -> Decimal:
    try:
        number = Decimal(value)
        if number.is_finite() and 0 < number <= 1000:
            return number
    except InvalidOperation:
        pass
    raise argparse.ArgumentTypeError("Expected a positive decimal no greater than 1000")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Opt in to paid requests")
    parser.add_argument("--url", required=True)
    parser.add_argument("--budget-usd", type=positive_decimal, required=True)
    parser.add_argument("--input-usd-per-million", type=positive_decimal, required=True)
    parser.add_argument(
        "--output-usd-per-million", type=positive_decimal, required=True
    )
    parser.add_argument(
        "--max-requests", type=int, default=36, choices=range(1, 101), metavar="1–100"
    )
    parser.add_argument(
        "--seconds", type=int, default=300, choices=range(1, 601), metavar="1–600"
    )
    parser.add_argument("--artifacts-dir", type=Path)
    args = parser.parse_args()
    if not args.live:
        parser.error("The --live flag is required")
    try:
        repository = RepositoryRequest(url=args.url)
        settings = Settings()
    except ValidationError:
        parser.error("Invalid repository URL or application settings")
    budget = Budget(
        args.max_requests,
        args.budget_usd,
        args.input_usd_per_million,
        args.output_usd_per_million,
    )
    result, ok = asyncio.run(
        run(repository, settings, budget, args.seconds, args.artifacts_dir)
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
