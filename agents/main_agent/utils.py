import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import date
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]
DB_PATH = BASE_DIR / "data" / "shop.db"
TODAY = date(2026, 12, 15)

SYSTEM_PROMPT = (BASE_DIR / 'agents/main_agent/prompts/system_prompt.md').read_text(encoding="utf-8")
COURSES_INSTRUCTIONS = (BASE_DIR / 'info/courses.md').read_text(encoding="utf-8")


@dataclass(frozen=True)
class RefundRequest:
    email: str
    order_id: str
    course_title: str
    amount: int


@dataclass
class RefundConfirmation:
    pending: RefundRequest | None = None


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


def check_certificate_possibility(email: str, order_id: str) -> dict:
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row

        order = conn.execute("""
            SELECT
                o.id AS order_id,
                o.status AS order_status,
                o.progress_pct,
                c.email,
                co.title AS course_title
            FROM orders o
            JOIN customers c ON c.id = o.customer_id
            JOIN courses co ON co.id = o.course_id
            WHERE o.id = ?
              AND LOWER(c.email) = LOWER(?)
        """, (order_id, email.strip())).fetchone()

        if order is None:
            return {
                "eligible": False,
                "message": "Заказ не найден."
            }

        if order["order_status"] != "paid":
            return {
                "eligible": False,
                "message": "Сертификат доступен только по оплаченному заказу."
            }

        certificate = conn.execute("""
            SELECT status, created_at
            FROM certificates
            WHERE order_id = ?
        """, (order_id,)).fetchone()

        if certificate is not None and certificate["status"] == "issued":
            return {
                "eligible": True,
                "already_issued": True,
                "issued_at": certificate["created_at"],
                "message": "Сертификат уже выдан."
            }

        if order["progress_pct"] < 80:
            return {
                "eligible": False,
                "progress_pct": order["progress_pct"],
                "message": "Для получения сертификата необходимо пройти не менее 80% курса."
            }

        return {
            "eligible": True,
            "already_issued": False,
            "order_id": order["order_id"],
            "course_title": order["course_title"],
            "message": "Покупатель выполнил условия для получения сертификата."
        }