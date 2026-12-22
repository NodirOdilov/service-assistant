"""Пять инструментов. Схемы модели и проверка при вызове используют один реестр."""

from collections.abc import Callable
from functools import wraps

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.grounding import canonical_name
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

WAREHOUSES = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]
MAX_QTY = 2**63 - 1  # Максимальный INTEGER в SQLite учебной ERP.
_PARAMETERS = {
    "question": {"type": "string", "minLength": 1, "description": "Полный вопрос пользователя без изменений"},
    "part_id": {"type": "string", "pattern": "^P-[0-9]{4}[A-Z]?$", "description": "Артикул детали"},
    "warehouse": {"type": "string", "enum": WAREHOUSES},
    "qty": {"type": "integer", "minimum": 1, "maximum": MAX_QTY},
    "model": {"type": "string", "pattern": "^(AR|BZ|GS)-[0-9]{3}$", "description": "Код модели оборудования"},
}
_REGISTRY = {
    "search_knowledge": ("Поиск по графу. Ошибки, инструкции, детали, актуальные замены, поставщики.", ("question",)),
    "summarize_topic": ("Обзор по всей линейке, статистика отказов, сводный список.", ("question",)),
    "check_stock": ("Узнать остаток детали на складе.", ("part_id", "warehouse")),
    "get_price": ("Узнать цену детали в рублях.", ("part_id",)),
    "create_service_order": (
        "Передать заказ на подтверждение. Только по прямой просьбе оформить заказ с указанным количеством.",
        ("part_id", "warehouse", "qty", "model"),
    ),
}

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {field: _PARAMETERS[field] for field in fields},
                "required": list(fields),
                "additionalProperties": False,
            },
        },
    }
    for name, (description, fields) in _REGISTRY.items()
]


def validate_arguments(name: str, arguments: object) -> dict:
    """Единая проверка для прямого вызова и для агента, в том числе до подтверждения."""
    if name not in _REGISTRY:
        raise ValueError("Неизвестный инструмент.")
    fields = _REGISTRY[name][1]
    if not isinstance(arguments, dict) or arguments.keys() != set(fields):
        raise ValueError(f"Нужны только параметры {', '.join(fields)}.")
    result: dict = {}
    for field in fields:
        value = arguments[field]
        if field == "qty":
            if type(value) is not int or not 1 <= value <= MAX_QTY:
                raise ValueError("Количество должно быть положительным целым числом в диапазоне ERP.")
        else:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Параметр {field} должен быть непустой строкой.")
            value = value.strip()
            if field in ("part_id", "model"):
                kind = "Part" if field == "part_id" else "Model"
                value = canonical_name(kind, value, {})
                if not value or not value.isascii():
                    raise ValueError(f"Неверный формат {field}.")
            if field == "warehouse":
                value = next((city for city in WAREHOUSES if city.casefold() == value.casefold()), None)
                if not value:
                    raise ValueError("Неизвестный склад.")
        result[field] = value
    return result


def erp_error(name: str, exc: ErpNotFound | ErpRejected) -> dict:
    """Явный отказ ERP при записи отличается от отсутствия ответа на POST."""
    if isinstance(exc, ErpNotFound):
        result = {"error": f"Нет данных в ERP. {exc}"}
    else:
        result = {"error": f"ERP отклонила запрос. {exc}"}
    if name == "create_service_order":
        result["rejected"] = True
    return result


def _checked(name: str, function: Callable[..., dict]) -> Callable[..., dict]:
    """Отклоняет и лишние, и пропущенные аргументы без вызова сервиса."""
    fields = _REGISTRY[name][1]

    @wraps(function)
    def invoke(*args, **kwargs) -> dict:
        if len(args) > len(fields) or set(fields[: len(args)]) & kwargs.keys():
            return {"error": "Лишние или повторяющиеся параметры."}
        try:
            arguments = validate_arguments(name, {**dict(zip(fields[: len(args)], args, strict=True)), **kwargs})
        except ValueError as exc:
            return {"error": str(exc)}
        try:
            return function(**arguments)
        except (ErpNotFound, ErpRejected) as exc:
            return erp_error(name, exc)

    return invoke


class ToolSet(dict[str, Callable[..., dict]]):
    """Агент проверяет заказ по тому же индексу, что и поиск. Модель видит только пять инструментов."""

    def __init__(self, kb: KnowledgeBase, functions: dict[str, Callable[..., dict]]) -> None:
        super().__init__((name, _checked(name, function)) for name, function in functions.items())
        self.kb = kb


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Возвращает проверенные функции. ErpUnavailable обрабатывает цикл агента."""

    def search_knowledge(question: str) -> dict:
        answer = local_search(question, kb, llm)
        return {"answer": answer.text, "facts": answer.facts, "sources": answer.sources, "refused": answer.refused}

    def summarize_topic(question: str) -> dict:
        answer = global_search(question, kb, llm)
        return {"answer": answer.text, "sources": answer.sources, "refused": answer.refused}

    functions = {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": erp.get_stock,
        "get_price": erp.get_price,
        "create_service_order": erp.create_order,
    }
    return ToolSet(kb, functions)
