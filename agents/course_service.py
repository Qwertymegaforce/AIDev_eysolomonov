import sqlite3
from contextlib import closing
from pathlib import Path


def get_courses(database: Path) -> list[dict]:
    """Получить каталог курсов из базы магазина."""
    with closing(sqlite3.connect(database)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("""
            SELECT id, title, price, start_date, status
            FROM courses
        """).fetchall()
        return [dict(row) for row in rows]
