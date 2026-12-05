import sqlite3
from datetime import datetime

from agents.main_agent.agent import agent
from agents.main_agent.utils import (
    DB_PATH, 
    check_refund_possibility,
    check_certificate_possibility
)


@agent.tool_plain
def get_courses() -> list[dict]:
    """Получить информацию обо всех курсах магазина."""

    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row

        cursor = conn.execute("""
            SELECT id, title, price, start_date, status
            FROM courses
        """)

        return [dict(row) for row in cursor.fetchall()]



@agent.tool_plain
def get_customer_orders(email: str) -> list[dict]:
    """Найти все заказы покупателя по его email."""

    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row

        cursor = conn.execute("""
            SELECT
                o.id AS order_id,
                c.name AS customer_name,
                c.email,
                co.title AS course_title,
                o.amount,
                o.status,
                o.created_at,
                o.progress_pct,
                o.comment
            FROM orders o
            JOIN customers c ON o.customer_id = c.id
            JOIN courses co ON o.course_id = co.id
            WHERE LOWER(c.email) = LOWER(?)
            ORDER BY o.created_at DESC
        """, (email.strip(),))

        return [dict(row) for row in cursor.fetchall()]


@agent.tool_plain
def check_refund_eligibility(email: str, order_id: str) -> dict:
    """Проверить, имеет ли покупатель право на возврат заказа."""
    result = check_refund_possibility(email, order_id)
    return result


@agent.tool_plain
def execute_refund(email: str, order_id: str) -> dict:
    """Оформить возврат заказа после подтверждения покупателя."""

    eligibility = check_refund_possibility(email, order_id)

    if not eligibility["eligible"]:
        return {
            "success": False,
            "message": eligibility["reason"]
        }

    try:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("BEGIN IMMEDIATE")

            cursor = conn.execute("""
                SELECT o.id
                FROM orders o
                JOIN customers c ON c.id = o.customer_id
                WHERE o.id = ?
                  AND LOWER(c.email) = LOWER(?)
                  AND o.status = 'paid'
            """, (order_id, email.strip()))

            if cursor.fetchone() is None:
                return {
                    "success": False,
                    "message": "Заказ не найден или уже не оплачен."
                }

            conn.execute("""
                INSERT INTO refunds (order_id, amount, created_at, reason)
                VALUES (?, ?, ?, ?)
            """, (
                order_id,
                eligibility["refund_amount"],
                datetime.now().isoformat(),
                "Возврат по запросу покупателя"
            ))

            conn.execute("""
                UPDATE orders
                SET status = 'refunded'
                WHERE id = ?
            """, (order_id,))

        return {
            "success": True,
            "order_id": order_id,
            "refund_amount": eligibility["refund_amount"],
            "message": "Возврат оформлен. Деньги поступят на карту за 5–10 рабочих дней."
        }

    except sqlite3.IntegrityError:
        return {
            "success": False,
            "message": "Возврат по этому заказу уже существует."
        }


@agent.tool_plain
def check_certificate_eligibility(email: str, order_id: str) -> dict:
    """Проверить возможность получения сертификата по заказу."""
    result = check_certificate_possibility(email, order_id)
    return result


@agent.tool_plain
def issue_certificate(email: str, order_id: str) -> dict:
    """Выдать сертификат покупателю, если выполнены условия."""

    eligibility = check_certificate_possibility(email, order_id)

    if not eligibility["eligible"]:
        return {
            "success": False,
            "message": eligibility["message"]
        }

    if eligibility.get("already_issued"):
        return {
            "success": False,
            "message": "Сертификат уже выдан.",
            "issued_at": eligibility.get("issued_at")
        }

    try:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("BEGIN IMMEDIATE")

            eligibility = check_certificate_possibility(email, order_id)

            if not eligibility["eligible"]:
                return {
                    "success": False,
                    "message": eligibility["message"]
                }

            if eligibility.get("already_issued"):
                return {
                    "success": False,
                    "message": "Сертификат уже выдан.",
                    "issued_at": eligibility.get("issued_at")
                }

            created_at = datetime.now().isoformat(timespec="seconds")

            conn.execute("""
                INSERT INTO certificates (order_id, created_at, status)
                VALUES (?, ?, 'issued')
            """, (order_id, created_at))

        return {
            "success": True,
            "order_id": order_id,
            "issued_at": created_at,
            "message": "Сертификат успешно выдан. Он придет на email в течение 2-5 часов."
        }

    except sqlite3.IntegrityError:
        return {
            "success": False,
            "message": "Сертификат по этому заказу уже существует."
        }