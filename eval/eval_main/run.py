import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from unittest.mock import patch

from httpx2 import Request
from openai import DefaultAsyncHttpxClient
from pydantic_ai import capture_run_messages
from pydantic_ai.messages import (
    ModelResponse,
    RetryPromptPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from agents.general_utils import load_model_env_details
from eval.eval_main import evals
from eval.judge.agent import judge_agent


TESTS_PATH = Path(__file__).with_name("tests.jsonl")
REPEATS = 3
REQUEST_INTERVAL = 2.1  # Не более 30 запросов за минуту.


class RequestLimiter:
    def __init__(self) -> None:
        self.requests = 0
        self._next_request_at = 0.0
        self._lock = asyncio.Lock()

    async def before_request(self, _request: Request) -> None:
        async with self._lock:
            delay = self._next_request_at - monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            self._next_request_at = monotonic() + REQUEST_INTERVAL
            self.requests += 1


def _record_steps(messages, actor, steps):
    for message in messages:
        if isinstance(message, ModelResponse):
            steps.append({
                "actor": actor,
                "step": "model",
                "state": message.state,
                "input_tokens": message.usage.input_tokens,
                "output_tokens": message.usage.output_tokens,
            })
        for part in message.parts:
            if isinstance(part, UserPromptPart):
                steps.append({"actor": actor, "step": "input"})
            elif isinstance(part, ToolCallPart):
                steps.append({"actor": actor, "step": "tool_call", "tool": part.tool_name})
            elif isinstance(part, ToolReturnPart):
                steps.append({
                    "actor": actor, "step": "tool_return", "tool": part.tool_name, "outcome": part.outcome,
                })
            elif isinstance(part, RetryPromptPart):
                steps.append({"actor": actor, "step": "retry", "tool": part.tool_name})


def _trace_run(run_agent, actor, steps):
    async def traced(*args, **kwargs):
        with capture_run_messages() as captured:
            try:
                result = await run_agent(*args, **kwargs)
            except Exception:
                previous_messages = kwargs.get("message_history") or []
                _record_steps(captured[len(previous_messages):], actor, steps)
                raise

        _record_steps(result.new_messages(), actor, steps)
        return result

    return traced


async def run() -> Path:
    cases = [json.loads(line) for line in TESTS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
    results_path = TESTS_PATH.with_name(f"results-{timestamp}.jsonl")
    traces_path = TESTS_PATH.with_name("traces.jsonl")
    api_key, base_url, model_name = load_model_env_details()
    limiter = RequestLimiter()
    steps = []
    execute_refund = evals.main_chat.execute_refund

    def traced_execute_refund(request):
        steps.append({"actor": "chat", "step": "action", "tool": "execute_refund"})
        return execute_refund(request)

    async with DefaultAsyncHttpxClient(event_hooks={"request": [limiter.before_request]}) as client:
        model = OpenAIChatModel(
            model_name,
            provider=OpenAIProvider(base_url=base_url, api_key=api_key, http_client=client),
        )
        with (
            evals.agent.override(model=model),
            judge_agent.override(model=model),
            patch.object(evals.agent, "run", _trace_run(evals.agent.run, "agent", steps)),
            patch.object(judge_agent, "run", _trace_run(judge_agent.run, "judge", steps)),
            patch.object(evals.main_chat, "execute_refund", traced_execute_refund),
            results_path.open("x", encoding="utf-8") as results,
            traces_path.open("a", encoding="utf-8") as traces,
        ):
            for case in cases:
                for repeat in range(1, REPEATS + 1):
                    steps.clear()
                    started = monotonic()
                    requests_before = limiter.requests
                    try:
                        test = getattr(evals, case["function"])
                        verdict = await test(**case["params"])
                        status = "passed" if verdict.passed else "failed"
                        reason = verdict.reason
                    except Exception as error:
                        status = "error"
                        status_code = getattr(error, "status_code", None)
                        if status_code is None:
                            reason = f"{type(error).__name__}: {error}"
                        else:
                            reason = f"{type(error).__name__} (HTTP {status_code})"

                    record = {
                        **case,
                        "repeat": repeat,
                        "status": status,
                        "reason": reason,
                        "seconds": round(monotonic() - started, 3),
                        "http_requests": limiter.requests - requests_before,
                    }
                    results.write(json.dumps(record, ensure_ascii=False) + "\n")
                    results.flush()

                    input_tokens = sum(step.get("input_tokens", 0) for step in steps)
                    output_tokens = sum(step.get("output_tokens", 0) for step in steps)
                    trace = {
                        **record,
                        "batch": timestamp,
                        "steps": steps,
                        "tokens": {
                            "input": input_tokens,
                            "output": output_tokens,
                            "total": input_tokens + output_tokens,
                        },
                    }
                    traces.write(json.dumps(trace, ensure_ascii=False) + "\n")
                    traces.flush()
                    print(f"{case['case']} [{repeat}/{REPEATS}] {status} — {reason}", flush=True)

    return results_path


if __name__ == "__main__":
    path = asyncio.run(run())
    print(f"Результаты сохранены в {path}")
