import sqlite3
from contextlib import closing
from pathlib import Path

from agents.order_service import RefundConfirmation as RefundConfirmation
from agents.order_service import RefundRequest as RefundRequest


BASE_DIR = Path(__file__).resolve().parents[2]
DB_PATH = BASE_DIR / "data" / "shop.db"

SYSTEM_PROMPT = (BASE_DIR / 'agents/main_agent/prompts/system_prompt.md').read_text(encoding="utf-8")
COURSES_INSTRUCTIONS = (BASE_DIR / 'info/courses.md').read_text(encoding="utf-8")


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