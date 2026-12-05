import asyncio

from agents.main_agent.agent import agent
import agents.main_agent.tools

async def main():
    print("ИИ-агент запущен. Напиши 'exit' для выхода.\n")

    message_history = []

    while True:
        user_input = input("Вы: ").strip()

        if user_input.lower() == "exit":
            print("Завершение работы.")
            break

        if not user_input:
            continue

        result = await agent.run(
            user_input,
            message_history=message_history
        )

        message_history = result.all_messages()

        print(f"\nАгент: {result.output}\n")


if __name__ == "__main__":
    asyncio.run(main())