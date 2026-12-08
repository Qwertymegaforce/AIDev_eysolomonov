import sqlite3
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import date, datetime
from pathlib import Path


TODAY = date(2026, 12, 15)


@dataclass(frozen=True)
class RefundRequest:
    email: str
    order_id: str
    course_title: str
    amount: int


@dataclass
class RefundConfirmation:
    pending: RefundRequest | None = None


def get_customer_orders(database: Path, email: str) -> list[dict]:
    """Найти все заказы покупателя по его email."""

    with closing(sqlite3.connect(database)) as conn:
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
                o.progress_pct
            FROM orders o
            JOIN customers c ON o.customer_id = c.id
            JOIN courses co ON o.course_id = co.id
            WHERE LOWER(c.email) = LOWER(?)
            ORDER BY o.created_at DESC
        """, (email.strip(),))

        return [dict(row) for row in cursor.fetchall()]


def check_refund_eligibility(database: Path, email: str, order_id: str) -> dict:
    """Проверить, имеет ли покупатель право на возврат заказа."""
    with closing(sqlite3.connect(database)) as conn, conn:
        return check_refund_possibility(email, order_id, conn)


def prepare_refund(
    database: Path, confirmation: RefundConfirmation, email: str, order_id: str
) -> dict:
    """Подготовить возврат по просьбе покупателя. Подтверждение запросит интерфейс."""
    if confirmation.pending is not None:
        return {"message": "Сначала нужно подтвердить или отменить текущий возврат."}

    eligibility = check_refund_eligibility(database, email, order_id)
    if not eligibility["eligible"]:
        return eligibility

    confirmation.pending = RefundRequest(
        email=email.strip(),
        order_id=eligibility["order_id"],
        course_title=eligibility["course_title"],
        amount=eligibility["refund_amount"],
    )
    return {"message": "Возврат ожидает подтверждения покупателя в интерфейсе."}


def execute_refund(database: Path, request: RefundRequest) -> tuple[str, RefundRequest | None]:
    """Оформить подтверждённый возврат или вернуть заявку с обновлёнными данными."""
    try:
        with closing(sqlite3.connect(database)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")

            eligibility = check_refund_possibility(request.email, request.order_id, conn)
            if not eligibility["eligible"]:
                return eligibility["reason"], None

            current_request = replace(
                request,
                course_title=eligibility["course_title"],
                amount=eligibility["refund_amount"],
            )
            if current_request != request:
                return (
                    "Данные возврата изменились. Подтвердите обновлённую заявку.",
                    current_request,
                )

            conn.execute("""
                INSERT INTO refunds (order_id, amount, created_at, reason)
                VALUES (?, ?, ?, ?)
            """, (
                request.order_id,
                request.amount,
                datetime.now().isoformat(),
                "Возврат по запросу покупателя"
            ))

            conn.execute("""
                UPDATE orders
                SET status = 'refunded'
                WHERE id = ?
            """, (request.order_id,))

        return "Возврат оформлен. Деньги поступят на карту за 5–10 рабочих дней.", None

    except sqlite3.IntegrityError:
        return "Возврат по этому заказу уже существует.", None


def check_refund_possibility(
    email: str, order_id: str, conn: sqlite3.Connection
) -> dict:
    conn.row_factory = sqlite3.Row
    order = conn.execute("""
        SELECT
            o.id AS order_id,
            o.amount,
            o.status AS order_status,
            o.created_at,
            o.progress_pct,
            c.email,
            co.title AS course_title,
            co.start_date
        FROM orders o
        JOIN customers c ON c.id = o.customer_id
        JOIN courses co ON co.id = o.course_id
        WHERE o.id = ?
            AND LOWER(c.email) = LOWER(?)
    """, (order_id, email.strip())).fetchone()

    if order is None:
        return {
            "eligible": False,
            "reason": "Заказ не найден."
        }

    if order["order_status"] == "refunded":
        return {
            "eligible": False,
            "reason": "По этому заказу возврат уже выполнялся."
        }

    if order["order_status"] == "cancelled":
        return {
            "eligible": False,
            "reason": "Заказ отменён и не был оплачен."
        }

    if order["order_status"] != "paid":
        return {
            "eligible": False,
            "reason": "Заказ не оплачен."
        }

    payment_date = date.fromisoformat(order["created_at"][:10])
    start_date = date.fromisoformat(order["start_date"][:10])

    if start_date > TODAY:
        eligible = True

    else:
        eligible = (
            payment_date >= date(2026, 12, 1)
            and order["progress_pct"] < 30
        )

    if not eligible:
        return {
            "eligible": False,
            "reason": (
                "Условия возврата не выполнены: "
                "курс уже начался, а условия по дате оплаты "
                "и прогрессу не соблюдены."
            )
        }

    return {
        "eligible": True,
        "reason": "Условия возврата выполнены.",
        "order_id": order["order_id"],
        "course_title": order["course_title"],
        "refund_amount": order["amount"],
        "progress_pct": order["progress_pct"],
        "message": "После оформления возврата деньги поступят на карту за 5–10 рабочих дней."
    }
