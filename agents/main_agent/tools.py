import re
from pathlib import Path

from pydantic_ai import ModelRetry, RunContext

from agents import certificate_service, course_service, order_service
from agents.main_agent.agent import agent
from agents.main_agent.utils import (
    COURSES_INSTRUCTIONS,
    DB_PATH,
    RefundConfirmation,
    RefundRequest,
)


@agent.tool_plain
def load_skill(name: str) -> str:
    """Загрузить инструкции навыка. Доступный навык: refunds."""
    if name != "refunds":
        return "Неизвестный навык. Доступен refunds."

    return (Path(__file__).with_name("skills") / "refunds" / "SKILL.md").read_text(
        encoding="utf-8"
    )


@agent.tool_plain
def get_courses() -> list[dict]:
    """Получить информацию обо всех курсах магазина."""
    return course_service.get_courses(DB_PATH)


@agent.tool(retries=1)
def verify_course_price(ctx: RunContext[RefundConfirmation], course_id: int, price: int) -> dict:
    """Сверить цену из черновика ответа с ценой курса в каталоге."""
    course = next((course for course in get_courses() if course["id"] == course_id), None)
    if course is None:
        feedback = "Курс с таким номером не найден. Уточни номер курса через get_courses."
    elif price != course["price"]:
        feedback = f"Цена курса «{course['title']}» в каталоге: {course['price']} ₽. Исправь её и повтори проверку."
    else:
        return {"verified": True, "title": course["title"], "price": course["price"]}

    if ctx.retry == 0:
        raise ModelRetry(feedback)

    return {"verified": False, "message": "Не удалось подтвердить цену курса."}


@agent.tool_plain
def search_course_info(query: str) -> list[dict[str, str]]:
    """Найти разделы о программе, требованиях и формате курсов по названию и ключевым словам."""
    query = " ".join(query.casefold().split())
    word_pattern = r"[^\W_]{3,}"
    common_words = {
        "для", "как", "курс", "курса", "курсе", "курсы", "какой", "какие",
        "можно", "нужно", "про", "что", "это",
    }
    query_words = set(re.findall(word_pattern, query)) - common_words
    if not query_words:
        return []

    matches = []
    for section in re.split(r"^## ", COURSES_INSTRUCTIONS, flags=re.MULTILINE)[1:]:
        title, _, content = section.partition("\n")
        title = title.strip()
        title_words = set(re.findall(word_pattern, title.casefold()))
        content_words = set(re.findall(word_pattern, content.casefold()))
        score = (
            title.casefold() in query,
            len(query_words & title_words),
            len(query_words & content_words),
        )
        if any(score):
            matches.append((score, {"title": title, "content": content.strip()}))

    matches.sort(key=lambda match: match[0], reverse=True)
    return [result for _, result in matches[:3]]


@agent.tool_plain
def get_customer_orders(email: str) -> list[dict]:
    """Найти все заказы покупателя по его email."""
    return order_service.get_customer_orders(DB_PATH, email)


@agent.tool_plain
def check_refund_eligibility(email: str, order_id: str) -> dict:
    """Проверить, имеет ли покупатель право на возврат заказа."""
    return order_service.check_refund_eligibility(DB_PATH, email, order_id)


@agent.tool(sequential=True)
def prepare_refund(ctx: RunContext[RefundConfirmation], email: str, order_id: str) -> dict:
    """Подготовить возврат по просьбе покупателя. Подтверждение запросит интерфейс."""
    return order_service.prepare_refund(DB_PATH, ctx.deps, email, order_id)


def execute_refund(request: RefundRequest) -> tuple[str, RefundRequest | None]:
    """Оформить подтверждённый возврат или вернуть заявку с обновлёнными данными."""
    return order_service.execute_refund(DB_PATH, request)


@agent.tool_plain
def check_certificate_eligibility(email: str, order_id: str) -> dict:
    """Проверить возможность получения сертификата по заказу."""
    return certificate_service.check_certificate_eligibility(DB_PATH, email, order_id)


@agent.tool_plain
def issue_certificate(email: str, order_id: str) -> dict:
    """Выдать сертификат покупателю, если выполнены условия."""
    return certificate_service.issue_certificate(DB_PATH, email, order_id)
