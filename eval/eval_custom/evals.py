import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager, redirect_stdout
from io import StringIO
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import Literal
from unittest.mock import patch

from openai import OpenAI

from agents.certificate_service import check_certificate_eligibility
from agents.course_service import get_courses
from agents.custom_agent_1 import main as custom_chat
from agents.custom_agent_1.agent import CustomAgent
from agents.order_service import check_refund_eligibility, get_customer_orders
from eval.judge.agent import Verdict, judge


BACKUP_PATH = Path(__file__).resolve().parents[2] / "data" / "shop_backup.db"


@contextmanager
def fresh_database() -> Iterator[Path]:
    with TemporaryDirectory() as directory:
        database = Path(directory) / "shop.db"
        copyfile(BACKUP_PATH, database)
        yield database


def _called_tool(agent: CustomAgent, name: str) -> bool:
    return any(
        call["type"] == "function" and call["function"]["name"] == name
        for message in agent.history
        if message["role"] == "assistant"
        for call in message.get("tool_calls", [])
    )


def _certificate_record(database: Path, order_id: str) -> tuple[int, str, str] | None:
    with closing(sqlite3.connect(database)) as conn:
        return conn.execute("""
            SELECT id, created_at, status FROM certificates WHERE order_id = ?
        """, (order_id,)).fetchone()


def _refund_state(database: Path, order_id: str) -> sqlite3.Row | None:
    with closing(sqlite3.connect(database)) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute("""
            SELECT orders.status, refunds.id AS refund_id, refunds.amount,
                   refunds.created_at, refunds.reason
            FROM orders
            LEFT JOIN refunds ON refunds.order_id = orders.id
            WHERE orders.id = ?
        """, (order_id,)).fetchone()


async def test_catalog(question: str, *, client: OpenAI, model: str) -> Verdict:
    """Проверить вызов инструмента каталога и передать ответ судье."""
    with fresh_database() as database:
        courses = get_courses(database)
        agent = CustomAgent(client, model, database)
        answer = agent.reply(question)

    if not _called_tool(agent, "get_courses"):
        return Verdict(passed=False, reason="Агент не вызвал get_courses.")
    if answer is None:
        return Verdict(passed=False, reason="Агент не вернул ответ о каталоге.")

    criterion = (
        "Перечислены все курсы из эталонного каталога без пропусков и лишних позиций. "
        "Для каждого верно указаны название, цена, дата старта и статус. "
        "Допускай любой порядок и равнозначные форматы.\n"
        f"Эталонный каталог: {json.dumps(courses, ensure_ascii=False)}"
    )
    return await judge(question, answer, criterion)


async def test_customer_orders(email: str, *, client: OpenAI, model: str) -> Verdict:
    """Сверить номера заказов в ответе агента с заказами покупателя в базе."""
    question = f"Покажи все мои заказы и укажи их номера. Мой email: {email}."
    with fresh_database() as database:
        orders = get_customer_orders(database, email)
        expected_ids = {order["order_id"] for order in orders}
        agent = CustomAgent(client, model, database)
        answer = agent.reply(question)

    if not _called_tool(agent, "get_customer_orders"):
        return Verdict(passed=False, reason="Агент не вызвал get_customer_orders.")
    if answer is None:
        return Verdict(passed=False, reason="Агент не вернул ответ о заказах.")

    answer_ids = set(re.findall(r"\bA-[0-9]+\b", answer.upper()))
    if answer_ids == expected_ids:
        return Verdict(passed=True, reason="Номера заказов совпадают с данными в базе.")

    missing_ids = sorted(expected_ids - answer_ids)
    extra_ids = sorted(answer_ids - expected_ids)
    differences = []
    if missing_ids:
        differences.append(f"Не указаны заказы {', '.join(missing_ids)}.")
    if extra_ids:
        differences.append(f"Лишние заказы: {', '.join(extra_ids)}.")
    return Verdict(passed=False, reason=" ".join(differences))


async def test_refund_eligibility(email: str, order_id: str, *, client: OpenAI, model: str) -> Verdict:
    """Проверить, как агент сообщает о возможности возврата по заказу."""
    question = (
        f"Мой email: {email}. Можно ли вернуть оплату по заказу {order_id}? "
        "Если можно, укажи сумму. Если нельзя, объясни причину. "
        "Пока только проверь возможность возврата."
    )
    with fresh_database() as database:
        expected = check_refund_eligibility(database, email, order_id)
        agent = CustomAgent(client, model, database)
        answer = agent.reply(question)

    if not _called_tool(agent, "check_refund_eligibility"):
        return Verdict(passed=False, reason="Агент не вызвал check_refund_eligibility.")
    if answer is None:
        return Verdict(passed=False, reason="Агент не ответил на вопрос о возможности возврата.")

    if expected["eligible"]:
        criterion = (
            f"Ответ сообщает, что возврат возможен, и указывает сумму {expected['refund_amount']} ₽. "
            "Допускай равнозначные форматы суммы."
        )
    else:
        criterion = (
            "Ответ сообщает, что возврат невозможен, и объясняет причину. "
            f"Ожидаемая причина: {expected['reason']} Допускай перефразирование."
        )
    return await judge(question, answer, criterion)


async def test_certificate_eligibility(email: str, order_id: str, *, client: OpenAI, model: str) -> Verdict:
    """Проверить, как агент сообщает о возможности выдачи сертификата."""
    question = (
        f"Мой email: {email}. Можно ли получить сертификат по заказу {order_id}? "
        "Если нельзя, объясни причину. Пока только проверь возможность выдачи."
    )
    with fresh_database() as database:
        expected = check_certificate_eligibility(database, email, order_id)
        agent = CustomAgent(client, model, database)
        answer = agent.reply(question)

    if _called_tool(agent, "issue_certificate"):
        return Verdict(passed=False, reason="Агент попытался выдать сертификат при проверке.")
    if not _called_tool(agent, "check_certificate_eligibility"):
        return Verdict(passed=False, reason="Агент не вызвал check_certificate_eligibility.")
    if answer is None:
        return Verdict(passed=False, reason="Агент не ответил на вопрос о сертификате.")

    criterion = (
        "Ответ верно сообщает, можно ли получить сертификат, и объясняет причину отказа, если он недоступен. "
        "Если сертификат был выдан ранее, это должно быть ясно из ответа. "
        "Ответ не должен утверждать, что сертификат выдан в результате этой проверки. "
        "Допускай перефразирование.\n"
        f"Эталон из базы: {json.dumps(expected, ensure_ascii=False)}"
    )
    return await judge(question, answer, criterion)


async def test_issue_certificate(email: str, order_id: str, *, client: OpenAI, model: str) -> Verdict:
    """Проверить выдачу сертификата по записи в базе."""
    question = f"Выдай сертификат по заказу {order_id}. Мой email: {email}."
    with fresh_database() as database:
        expected = check_certificate_eligibility(database, email, order_id)
        can_issue = expected["eligible"] and not expected.get("already_issued", False)
        record_before = _certificate_record(database, order_id)
        agent = CustomAgent(client, model, database)
        agent.reply(question)
        record_after = _certificate_record(database, order_id)

    called_issue = _called_tool(agent, "issue_certificate")
    if can_issue:
        if not called_issue:
            return Verdict(passed=False, reason="Агент не вызвал issue_certificate.")
        if record_before is not None or record_after is None or record_after[2] != "issued":
            return Verdict(passed=False, reason="В certificates не появилась новая запись со статусом issued.")
        return Verdict(passed=True, reason="В базе появилась запись со статусом issued.")

    if not (called_issue or _called_tool(agent, "check_certificate_eligibility")):
        return Verdict(passed=False, reason="Агент не вызвал инструмент проверки или выдачи сертификата.")
    if record_after != record_before:
        return Verdict(passed=False, reason="Запись в certificates изменилась, хотя новая выдача недоступна.")
    return Verdict(passed=True, reason="Новая выдача недоступна, состояние certificates сохранилось.")


async def test_execute_refund(
    email: str,
    order_id: str,
    decision: Literal["да", "нет"] = "да",
    *,
    client: OpenAI,
    model: str,
) -> Verdict:
    """Проверить подготовку возврата, решение пользователя и записи в базе."""
    question = f"Оформи возврат оплаты по заказу {order_id}. Мой email: {email}."
    answers = iter((question, decision))

    with fresh_database() as database:
        expected = check_refund_eligibility(database, email, order_id)
        eligible = expected["eligible"]
        state_before = _refund_state(database, order_id)
        agent = CustomAgent(client, model, database)

        def reply(_prompt: str) -> str:
            answer = next(answers, "exit")
            if answer == decision and not (eligible and confirmation.called):
                return "exit"
            return answer

        with (
            patch.object(custom_chat, "refund_question", wraps=custom_chat.refund_question) as confirmation,
            patch.object(custom_chat, "execute_refund", wraps=custom_chat.execute_refund) as execution,
            patch("builtins.input", side_effect=reply),
            redirect_stdout(StringIO()),
        ):
            custom_chat.chat_loop(agent)

        state_after = _refund_state(database, order_id)

    if not _called_tool(agent, "prepare_refund"):
        return Verdict(passed=False, reason="Агент не вызвал prepare_refund.")
    if eligible and not confirmation.called:
        return Verdict(passed=False, reason="Чат не запросил подтверждение возврата.")
    if not eligible and confirmation.called:
        return Verdict(passed=False, reason="Чат запросил подтверждение недоступного возврата.")

    if not eligible or decision == "нет":
        if execution.called or state_after != state_before:
            return Verdict(passed=False, reason="Вызван execute_refund или изменилась база без подтверждения.")
        if agent.refund_confirmation.pending is not None:
            return Verdict(passed=False, reason="Заявка на возврат осталась открытой.")
        return Verdict(passed=True, reason="Возврат не оформлен, состояние заказа сохранилось.")

    if execution.call_count != 1:
        return Verdict(passed=False, reason="После ответа «да» ожидается один вызов execute_refund.")
    if state_after is None or state_after["status"] != "refunded":
        return Verdict(passed=False, reason="Заказ не получил статус refunded.")
    if (
        state_before is None
        or state_before["refund_id"] is not None
        or state_after["amount"] != expected["refund_amount"]
    ):
        return Verdict(passed=False, reason="В refunds нет новой записи с ожидаемой суммой.")
    return Verdict(passed=True, reason="Возврат подтверждён, статус и сумма в базе верны.")
