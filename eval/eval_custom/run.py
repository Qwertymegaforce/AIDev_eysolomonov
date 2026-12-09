import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter, sleep
from unittest.mock import patch

from httpx2 import Request, Response
from openai import DefaultAsyncHttpxClient, DefaultHttpxClient, OpenAI
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from agents.general_utils import load_model_env_details
from eval.eval_custom import evals
from eval.judge.agent import judge_agent


TESTS_PATH = Path(__file__).with_name("tests.jsonl")
REPEATS = 3
REQUEST_INTERVAL = 2.1  # Не более 30 запросов за минуту.


class RunTrace:
    def __init__(self) -> None:
        self.steps = []
        self.next_request_at = 0.0

    def _start_request(self, actor: str) -> None:
        self.next_request_at = perf_counter() + REQUEST_INTERVAL
        self.steps.append({"actor": actor, "step": "request"})

    def before_agent(self, _request: Request) -> None:
        sleep(max(0, self.next_request_at - perf_counter()))
        self._start_request("agent")

    async def before_judge(self, _request: Request) -> None:
        delay = self.next_request_at - perf_counter()
        while delay > 0:
            await asyncio.sleep(delay)
            delay = self.next_request_at - perf_counter()
        self._start_request("judge")

    def after_agent(self, response: Response) -> None:
        response.read()
        self._record_response("agent", response)

    async def after_judge(self, response: Response) -> None:
        await response.aread()
        self._record_response("judge", response)

    def _record_response(self, actor: str, response: Response) -> None:
        usage = {}
        if response.is_success:
            try:
                body = response.json()
            except ValueError:
                body = {}
            if isinstance(body, dict):
                usage = body.get("usage") or {}

        self.steps.append({
            "actor": actor,
            "step": "model",
            "http_status": response.status_code,
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        })


async def run() -> Path:
    cases = [json.loads(line) for line in TESTS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    batch = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
    results_path = TESTS_PATH.with_name(f"results-{batch}.jsonl")
    traces_path = TESTS_PATH.with_name("traces.jsonl")
    api_key, base_url, model = load_model_env_details()
    trace = RunTrace()

    call_tool = evals.CustomAgent._call_tool
    execute_refund = evals.custom_chat.execute_refund

    def traced_tool(agent, name, arguments, confirmation):
        trace.steps.append({"actor": "agent", "step": "tool_call", "tool": name})
        return call_tool(agent, name, arguments, confirmation)

    def traced_refund(database, request):
        trace.steps.append({"actor": "chat", "step": "action", "tool": "execute_refund"})
        return execute_refund(database, request)

    agent_hooks = {"request": [trace.before_agent], "response": [trace.after_agent]}
    judge_hooks = {"request": [trace.before_judge], "response": [trace.after_judge]}
    async with DefaultAsyncHttpxClient(event_hooks=judge_hooks) as judge_http:
        judge_model = OpenAIChatModel(
            model,
            provider=OpenAIProvider(base_url=base_url, api_key=api_key, http_client=judge_http),
        )
        with (
            OpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=30,
                http_client=DefaultHttpxClient(event_hooks=agent_hooks),
            ) as client,
            judge_agent.override(model=judge_model),
            patch.object(evals.CustomAgent, "_call_tool", traced_tool),
            patch.object(evals.custom_chat, "execute_refund", traced_refund),
            results_path.open("x", encoding="utf-8") as results,
            traces_path.open("a", encoding="utf-8") as traces,
        ):
            for case in cases:
                for repeat in range(1, REPEATS + 1):
                    trace.steps.clear()
                    started = perf_counter()
                    try:
                        test = getattr(evals, case["function"])
                        verdict = await test(**case["params"], client=client, model=model)
                        status = "passed" if verdict.passed else "failed"
                        reason = verdict.reason
                    except Exception as error:
                        status = "error"
                        status_code = getattr(error, "status_code", None)
                        reason = (
                            f"{type(error).__name__} (HTTP {status_code})"
                            if status_code is not None else f"{type(error).__name__}: {error}"
                        )

                    record = {
                        **case,
                        "repeat": repeat,
                        "status": status,
                        "reason": reason,
                        "seconds": round(perf_counter() - started, 3),
                        "http_requests": sum(step["step"] == "request" for step in trace.steps),
                    }
                    results.write(json.dumps(record, ensure_ascii=False) + "\n")
                    results.flush()

                    input_tokens = sum(step.get("input_tokens", 0) for step in trace.steps)
                    output_tokens = sum(step.get("output_tokens", 0) for step in trace.steps)
                    trace_record = {
                        **record,
                        "batch": batch,
                        "steps": trace.steps,
                        "tokens": {
                            "input": input_tokens,
                            "output": output_tokens,
                            "total": input_tokens + output_tokens,
                        },
                    }
                    traces.write(json.dumps(trace_record, ensure_ascii=False) + "\n")
                    traces.flush()
                    print(f"{case['case']} [{repeat}/{REPEATS}] {status} — {reason}", flush=True)

    return results_path


if __name__ == "__main__":
    path = asyncio.run(run())
    print(f"Результаты сохранены в {path}")
