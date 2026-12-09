import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path


def check_certificate_eligibility(database: Path, email: str, order_id: str) -> dict:
    with closing(sqlite3.connect(database)) as conn:
        return _check_eligibility(conn, email, order_id)


def issue_certificate(database: Path, email: str, order_id: str) -> dict:
    try:
        with closing(sqlite3.connect(database)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            eligibility = _check_eligibility(conn, email, order_id)

            if not eligibility["eligible"]:
                return {"success": False, "message": eligibility["message"]}

            if eligibility["already_issued"]:
                return {
                    "success": False,
                    "message": eligibility["message"],
                    "issued_at": eligibility["issued_at"],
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
            "message": "Сертификат успешно выдан. Он придет на email в течение 2-5 часов.",
        }
    except sqlite3.IntegrityError:
        return {"success": False, "message": "Сертификат по этому заказу уже существует."}


def _check_eligibility(conn: sqlite3.Connection, email: str, order_id: str) -> dict:
    conn.row_factory = sqlite3.Row
    order = conn.execute("""
        SELECT o.id AS order_id, o.status AS order_status, o.progress_pct,
               co.title AS course_title
        FROM orders o
        JOIN customers c ON o.customer_id = c.id
        JOIN courses co ON o.course_id = co.id
        WHERE o.id = ? AND LOWER(c.email) = LOWER(?)
    """, (order_id, email.strip())).fetchone()

    if order is None:
        return {"eligible": False, "message": "Заказ не найден."}

    if order["order_status"] != "paid":
        return {"eligible": False, "message": "Сертификат доступен только по оплаченному заказу."}

    certificate = conn.execute("""
        SELECT created_at
        FROM certificates
        WHERE order_id = ? AND status = 'issued'
    """, (order_id,)).fetchone()

    if certificate is not None:
        return {
            "eligible": True,
            "already_issued": True,
            "issued_at": certificate["created_at"],
            "message": "Сертификат уже выдан.",
        }

    if order["progress_pct"] < 80:
        return {
            "eligible": False,
            "progress_pct": order["progress_pct"],
            "message": "Для получения сертификата необходимо пройти не менее 80% курса.",
        }

    return {
        "eligible": True,
        "already_issued": False,
        "order_id": order["order_id"],
        "course_title": order["course_title"],
        "message": "Покупатель выполнил условия для получения сертификата.",
    }
