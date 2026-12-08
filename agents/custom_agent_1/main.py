from pathlib import Path

from openai import APIError, OpenAI

from agents.general_utils import load_model_env_details
from agents.order_service import RefundRequest, execute_refund

from .agent import CustomAgent


DB_PATH = Path(__file__).resolve().parents[2] / "data" / "shop.db"


def refund_question(request: RefundRequest) -> str:
    amount = f"{request.amount:,}".replace(",", " ")
    return (
        f"Вернуть {amount} ₽ по заказу {request.order_id} "
        f"на курс «{request.course_title}»? Введите «да» или «нет»."
    )


def chat_loop(agent: CustomAgent) -> None:
    print("Агент с собственным циклом запущен. Для выхода введите exit.\n")
    while True:
        try:
            user_input = input("Вы: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nЗавершение работы.")
            return

        command = user_input.casefold()
        if command == "exit":
            print("Завершение работы.")
            return
        if not user_input:
            continue

        confirmation = agent.refund_confirmation
        if confirmation.pending is not None:
            request = confirmation.pending
            if command == "да":
                answer, confirmation.pending = execute_refund(agent.database, request)
                if confirmation.pending is not None:
                    answer += f"\n{refund_question(confirmation.pending)}"
            elif command == "нет":
                confirmation.pending = None
                answer = f"Возврат по заказу {request.order_id} отменён."
            else:
                print(f"\nАгент: {refund_question(request)}\n")
                continue
            agent.history.extend([
                {"role": "user", "content": user_input},
                {"role": "assistant", "content": answer},
            ])
        else:
            try:
                answer = agent.reply(user_input)
            except APIError:
                print("\nАгент: Ошибка при обращении к модели. Попробуйте ещё раз.\n")
                continue
            if answer is None:
                request = agent.refund_confirmation.pending
                assert request is not None
                answer = refund_question(request)
                agent.history.append({"role": "assistant", "content": answer})

        print(f"\nАгент: {answer}\n")


def main() -> None:
    api_key, base_url, model = load_model_env_details()
    with OpenAI(api_key=api_key, base_url=base_url, timeout=30, max_retries=0) as client:
        chat_loop(CustomAgent(client, model, DB_PATH))


if __name__ == "__main__":
    main()
