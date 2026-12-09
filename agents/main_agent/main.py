import asyncio

import pydantic_ai
from pydantic_ai import UsageLimits
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart

from agents.main_agent.agent import agent
from agents.main_agent.tools import execute_refund
from agents.main_agent.utils import RefundConfirmation, RefundRequest


pydantic_ai.BANNER_ENABLED = False

TURN_TOKEN_LIMIT = 30_000


def refund_question(request: RefundRequest) -> str:
    amount = f"{request.amount:,}".replace(",", " ")
    return (
        f"Вернуть {amount} ₽ по заказу {request.order_id} "
        f"на курс «{request.course_title}»? Введите «да» или «нет»."
    )


async def main(token_limit: int = TURN_TOKEN_LIMIT):
    print("ИИ-агент запущен. Напишите 'exit' для выхода.\n")

    message_history = []
    refund_confirmation = RefundConfirmation()

    while True:
        user_input = input("Вы: ").strip()
        command = user_input.casefold()

        if command == "exit":
            print("Завершение работы.")
            break
        if not user_input:
            continue

        pending_refund = refund_confirmation.pending
        if pending_refund is not None:
            if command not in {"да", "нет"}:
                print(f"\nАгент: {refund_question(pending_refund)}\n")
                continue

            if command == "да":
                message, refund_confirmation.pending = execute_refund(pending_refund)
                if refund_confirmation.pending is not None:
                    message += f"\n{refund_question(refund_confirmation.pending)}"
            else:
                refund_confirmation.pending = None
                message = f"Возврат по заказу {pending_refund.order_id} отменён."

            message_history.append(ModelRequest(parts=[UserPromptPart(content=user_input)]))
            message_history.append(ModelResponse(parts=[TextPart(content=message)]))
            print(f"\nАгент: {message}\n")
            continue

        try:
            result = await agent.run(
                user_input,
                message_history=message_history,
                deps=refund_confirmation,
                usage_limits=UsageLimits(total_tokens_limit=token_limit),
            )
        except UsageLimitExceeded:
            refund_confirmation.pending = None
            print("\nАгент: Извините, не удалось завершить ответ: достигнут лимит токенов.\n")
            continue

        message_history = result.all_messages()
        if refund_confirmation.pending is not None:
            message = refund_question(refund_confirmation.pending)
            message_history.append(ModelResponse(parts=[TextPart(content=message)]))
        else:
            message = result.output

        print(f"\nАгент: {message}\n")


if __name__ == "__main__":
    asyncio.run(main())
