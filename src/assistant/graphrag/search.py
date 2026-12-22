"""Локальный обход графа и Map-Reduce по сообществам (FR-4, FR-5, FR-10)."""

import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations, pairwise

import networkx as nx

from assistant.graphrag.communities import LineStats, line_stats
from assistant.infra.grounding import code_type, find_codes, find_names, normalize_code
from assistant.infra.llm import LLMClient, LLMError
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

Edge = tuple[str, str]
_REFUSAL = "В базе знаний не найдено."
_BUDGET = 8000


def _refuse() -> Answer:
    return Answer(_REFUSAL, refused=True)


def _documents(chunks: Iterable[str]) -> set[str]:
    return {chunk.split("#", 1)[0] for chunk in chunks}


def _mentions(text: str, kb: KnowledgeBase) -> set[str]:
    codes = {f"{code_type(code)}:{code}" for code in find_codes(text)}
    names = find_names(text, kb.vocabulary)
    # Название узла может входить в имя компании. Проверяем и остальные вхождения в той же фразе.
    outside_suppliers = text.lower()
    for kind, name in names:
        if kind == "Supplier":
            outside_suppliers = outside_suppliers.replace(name.lower(), " ")
    return codes | {
        f"{kind}:{name}" for kind, name in names if kind != "Component" or name.lower() in outside_suppliers
    }


def _discover(graph: nx.DiGraph, anchors: set[str]) -> set[Edge]:
    """При обходе игнорирует направление рёбер, затем восстанавливает исходные утверждения."""
    if len(anchors) == 1:
        return set(nx.ego_graph(graph, next(iter(anchors)), radius=2, undirected=True).edges)
    view = graph.to_undirected(as_view=True)
    edges = set()
    for a, b in combinations(sorted(anchors), 2):
        for path in nx.all_simple_paths(view, a, b, cutoff=3):
            for u, v in pairwise(path):
                edges.update(edge for edge in ((u, v), (v, u)) if graph.has_edge(*edge))
    return edges


@dataclass
class _Proof:
    """Подтверждение запрошенной связи с учётом направления, независимое от ответа модели."""

    edges: set[Edge]
    targets: set[str]
    statement: str
    historical: bool = False


def _procedure(graph: nx.DiGraph, anchors: set[str], edges: set[Edge]) -> _Proof | None:
    """Добавляет единственный регламент для запрошенного кода вне пути между опорами."""
    if any(graph.nodes[n]["type"] not in {"Model", "Component", "ErrorCode"} for n in anchors):
        return None
    components = {n for n in anchors if graph.nodes[n]["type"] == "Component"}
    errors = {n for n in anchors if graph.nodes[n]["type"] == "ErrorCode"}
    indicators = {(u, v) for u, v in edges if v in components and graph[u][v]["type"] == "INDICATES"}
    if not errors:
        errors = {u for u, _ in indicators}
    if len(errors) != 1:
        return None
    code = errors.pop()
    proof = {(u, v) for u, v in indicators if u == code}
    if components and {v for _, v in proof} != components:
        return None
    targets = {n for n, e in graph[code].items() if e["type"] == "FIXED_BY"}
    if len(targets) != 1:
        return None
    target = next(iter(targets))
    if not graph[code][target]["sources"]:
        return None
    edges.add((code, target))
    proof.add((code, target))
    return _Proof(proof, targets, f"Регламент ремонта — {graph.nodes[target]['name']}.")


def replacement_path(graph: nx.DiGraph, part: str) -> tuple[str, ...] | None:
    """Возвращает единственную документированную цепочку от исходной детали к действующей."""
    if part not in graph or graph.nodes[part]["type"] != "Part":
        return None
    replacements = nx.subgraph_view(graph, filter_edge=lambda u, v: graph[u][v]["type"] == "REPLACED_BY")
    # Ищем весь связный фрагмент, включая альтернативные продолжения любого предшественника.
    nodes = nx.node_connected_component(replacements.to_undirected(as_view=True), part)
    chain = replacements.subgraph(nodes)
    if any(chain.in_degree(n) > 1 or chain.out_degree(n) > 1 for n in nodes):
        return None
    if not nx.is_directed_acyclic_graph(chain) or any(not e["sources"] for _, _, e in chain.edges(data=True)):
        return None
    return tuple(nx.topological_sort(chain))


def _part_type(graph: nx.DiGraph, anchors: set[str], edges: set[Edge]) -> _Proof | None:
    """Устанавливает вид узла по исходному артикулу, сохраняя направление каждой замены."""
    parts = [n for n in anchors if graph.nodes[n]["type"] == "Part"]
    path = replacement_path(graph, parts[0]) if len(parts) == 1 else None
    if not path:
        return None
    types = {(p, v) for p in path for v, e in graph[p].items() if e["type"] == "IS_A"}
    targets = {v for _, v in types}
    if len(targets) != 1:
        return None
    component = next(iter(targets))
    source = (path[0], component)
    if source not in types or not graph.edges[source]["sources"]:
        return None
    statement = f"Вид узла — {graph.nodes[component]['name']}."
    if parts[0] == path[0]:
        return _Proof({source}, targets, statement) if source in edges else None
    proof = {source, *pairwise(path)}
    edges.update(proof)
    statement += f" Актуальная деталь — {graph.nodes[path[-1]]['name']}."
    return _Proof(proof, targets | {path[-1]}, statement, historical=True)


def _part_context(
    graph: nx.DiGraph, anchors: set[str], edges: set[Edge], supplier: bool, list_models: bool, historical: bool = False
) -> _Proof | None:
    """Связывает искомую модель с узлом до перехода по цепочке замен."""
    parts = {n for n in anchors if graph.nodes[n]["type"] == "Part"}
    models = {n for n in anchors if graph.nodes[n]["type"] == "Model"}
    errors = {n for n in anchors if graph.nodes[n]["type"] == "ErrorCode"}
    components = {n for n in anchors if graph.nodes[n]["type"] == "Component"}
    proof = {(u, v) for u, v in edges if u in errors and graph[u][v]["type"] == "INDICATES"}
    if errors != {u for u, _ in proof}:
        return None
    components.update(v for _, v in proof)
    if len(components) > 1 or len(parts) > 1:
        return None

    named_part = next(iter(parts), None)
    path = None
    if models:
        if len(models) != 1 or not (parts or components):
            return None
        model = next(iter(models))
        installed = {v for u, v in edges if u == model and graph[u][v]["type"] == "HAS_PART"}
        if components:
            component = next(iter(components))
            installed &= {u for u, v in edges if v == component and graph[u][v]["type"] == "IS_A"}
        if supplier and named_part:
            # Руководство подтверждает штатную деталь, а бюллетени — путь от неё
            # к указанному артикулу. Применимость в обратную сторону не следует.
            path = replacement_path(graph, named_part)
            if not path:
                return None
            installed.intersection_update(path[: path.index(named_part) + 1])
        elif parts and not components:
            installed &= parts
        elif parts and parts != installed:
            return None
        parts = installed
        proof.update((model, p) for p in parts)
    if len(parts) != 1:
        return None

    root = next(iter(parts))
    if components:
        edge = (root, next(iter(components)))
        if edge not in edges or graph.edges[edge]["type"] != "IS_A":
            return None
        proof.add(edge)
    path = path or replacement_path(graph, root)
    if not path:
        return None
    terminal = path[-1]
    # Для заказа нужна только цепочка вперёд от запрошенной детали, для списка моделей — вся история.
    proof.update(pairwise(path if list_models else path[path.index(root) :]))
    sku = graph.nodes[terminal]["name"]

    if list_models:
        # При двух заменах руководство лежит за пределами окрестности радиуса два.
        origin = path[0]
        parents = {u for u, _, e in graph.in_edges(origin, data=True) if e["type"] == "HAS_PART"}
        if not parents or any(not graph[n][origin]["sources"] for n in parents):
            return None
        proof.update((n, origin) for n in parents)
        edges.update(proof)
        names = ", ".join(sorted(graph.nodes[n]["name"] for n in parents))
        statement = f"Исходная деталь {graph.nodes[origin]['name']} установлена в {names}"
        if origin != terminal:
            statement += f", актуальная замена — {sku}"
            parents.add(terminal)
        return _Proof(proof, parents, statement + ".", historical=origin != terminal)
    if supplier:
        requested = (named_part or root) if historical else terminal
        sellers = {n for n, edge in graph[requested].items() if edge["type"] == "SUPPLIED_BY"}
        if len(sellers) != 1:
            return None
        seller = sellers.pop()
        proof.add((requested, seller))
        if any(not graph.edges[edge]["sources"] for edge in proof):
            return None
        edges.add((requested, seller))
        if requested != terminal:
            original = graph.nodes[requested]["name"]
            statement = (
                f"До замены деталь {original} поставляла компания «{graph.nodes[seller]['name']}». "
                f"Актуальная замена — {sku}."
            )
            return _Proof(proof, {requested, seller, terminal}, statement, historical=True)
        return _Proof(proof, {terminal, seller}, f"Деталь {sku} поставляет «{graph.nodes[seller]['name']}».")
    return _Proof(proof, {terminal}, f"Актуальная деталь — {sku}.") if proof else None


def _focus(question: str, graph: nx.DiGraph, anchors: set[str], edges: set[Edge]) -> _Proof | None:
    """Проверяет уточнения к вопросу независимо от того, какой факт требуется найти."""
    models = {n for n in anchors if graph.nodes[n]["type"] == "Model"}
    lines = {n for n in anchors if graph.nodes[n]["type"] == "ProductLine"}
    if not models:
        return _intent(question, graph, anchors, edges)
    if len(models) != 1:
        return None
    model = models.pop()
    membership = {n for n, e in graph[model].items() if e["type"] == "BELONGS_TO"}
    if lines and (len(lines) != 1 or membership != lines):
        return None
    # Неизвестное название в кавычках не попадёт в find_names. Подстрока
    # известного названия также не подтверждает принадлежность к другой серии.
    named = re.findall(r'\b(?:линейк\w*|семейств\w*|сери\w*)\s*[«"„“]([^»"“”]+)[»"“”]', question, re.I)
    if named and {name.strip().casefold() for name in named} != {graph.nodes[n]["name"].casefold() for n in lines}:
        return None

    # Линейка остаётся опорой при обходе, но не подменяет цель вопроса.
    proof = _intent(question, graph, anchors - lines, edges)
    if not proof:
        return None
    proof.edges.update((model, line) for line in lines)
    errors = {n for n in anchors if graph.nodes[n]["type"] == "ErrorCode"}
    repairs = {u for u, v in proof.edges if graph[u][v]["type"] == "FIXED_BY"}
    errors.update(repairs)
    if errors:
        if len(errors) != 1:
            return None
        code = errors.pop()
        indicated = {n for n, e in graph[code].items() if e["type"] == "INDICATES"}
        if len(indicated) != 1:
            return None
        component = indicated.pop()
        # Состав модели и код ошибки должны встречаться в одном руководстве,
        # хотя могут принадлежать разным фрагментам. Одного отчёта о выезде недостаточно.
        candidates = []
        for part, relation in graph[model].items():
            if relation["type"] != "HAS_PART" or (part, component) not in edges:
                continue
            if graph[part][component]["type"] != "IS_A":
                continue
            path = {(model, part), (part, component), (code, component)}
            # Для регламента и моделей линейки нужна общая документальная опора.
            # В графе без линейки состав может быть задан отдельными документами.
            if not path <= edges:
                continue
            if not (membership or repairs) or set.intersection(*(_documents(graph.edges[e]["sources"]) for e in path)):
                candidates.append(path)
        if len(candidates) != 1:
            return None
        proof.edges.update(candidates[0])
    return proof


def _intent(question: str, graph: nx.DiGraph, anchors: set[str], edges: set[Edge]) -> _Proof | None:
    """Выбирает запрошенную направленную связь и отсеивает случайные совпадения в окрестности."""
    q = question.casefold()
    kinds = {graph.nodes[n]["type"] for n in anchors}
    if re.search(r"статистик|чаще|наибольш|больше всего|частота", q):
        return None  # Для сравнения в пределах всей линейки локальной окрестности недостаточно.

    def direct(kind: str, label: str, reverse: bool = False) -> _Proof | None:
        found = {(u, v) for u, v in edges if (v if reverse else u) in anchors and graph[u][v]["type"] == kind}
        targets = {u if reverse else v for u, v in found}
        if len(targets) != 1:
            return None
        name = graph.nodes[next(iter(targets))]["name"]
        return _Proof(found, targets, f"{label} — {name}.")

    if "Procedure" not in kinds and re.search(r"регламент|процедур|инструкци", q):
        return _procedure(graph, anchors, edges)
    if "Procedure" in kinds and re.search(r"ошибк|код", q):
        return direct("FIXED_BY", "Код ошибки", reverse=True)
    if "Component" in kinds and "ErrorCode" not in kinds and "Model" not in kinds and "код" in q:
        return direct("INDICATES", "Код ошибки", reverse=True)

    supplier = bool(re.search(r"поставл|поставщ|снабжа", q))
    sku = supplier or re.search(r"детал|артикул|замен|заказ|закаж|склад|налич|стоит|стоим|цен[ауы]", q)
    describes_fault = "Model" not in kinds or re.search(r"означ|указ|расшифр|узел|узла|компонент", q)
    if "ErrorCode" in kinds and not sku and describes_fault:
        return direct("INDICATES", "Узел по коду ошибки")
    if "Part" in kinds and re.search(r"узел|узл|компонент", q) and not (supplier or "замен" in q or "модел" in q):
        return _part_type(graph, anchors, edges)
    if sku or {"Component", "Model"} <= kinds or {"ErrorCode", "Model"} <= kinds or "Part" in kinds:
        list_models = "Part" in kinds and "Model" not in kinds and "модел" in q and not supplier
        historical = bool(
            re.search(r"до замен|ранее|раньше|исходн|изначальн|стар(?:ой|ого|ую)|прежн|поставлял", q)
            and not re.search(r"сейчас|сегодня|после замен|актуальн|поставляет замену", q)
        )
        return _part_context(graph, anchors, edges, supplier, list_models, historical)
    if kinds == {"Model"} and re.search(r"линейк|семейств|сери[яию]", q):
        return direct("BELONGS_TO", "Линейка оборудования")
    return None


def _fact(graph: nx.DiGraph, edge: Edge) -> str:
    u, v = edge
    return f"{graph.nodes[u]['name']} -{graph[u][v]['type']}-> {graph.nodes[v]['name']}"


def _numbered(graph: nx.DiGraph, anchors: set[str], edges: set[Edge], proof: set[Edge]) -> tuple[str, list[Edge]]:
    def priority(edge: Edge) -> tuple:
        kind = graph.edges[edge]["type"]
        return edge not in proof, not anchors.intersection(edge), kind == "FAILED", kind, edge

    used, rows = [], []
    length = 0
    for edge in sorted(edges, key=priority):
        row = f"{len(rows) + 1}. {_fact(graph, edge)}"
        if length + len(row) > _BUDGET:
            continue
        used.append(edge)
        rows.append(row)
        length += len(row) + 1
    return "\n".join(rows), used


def _support(graph: nx.DiGraph, used: list[Edge], proof: set[Edge]) -> tuple[list[str], list[str]]:
    """Выбирает по документу для каждой связи, отдавая предпочтение источникам сразу для нескольких переходов."""
    documents = [_documents(graph.edges[e]["sources"]) for e in proof]
    counts = Counter(doc for group in documents for doc in group)
    cited = {min(group, key=lambda doc: (-counts[doc], doc)) for group in documents if group}
    return sorted(cited), [_fact(graph, edge) for edge in used if edge in proof]


def _unsupported(text: str) -> bool:
    return (
        not text.strip()
        or "в базе знаний не найдено" in text.casefold()
        or bool(re.search(r"\d\s*(?:руб|₽|шт)", text, flags=re.I))
        or bool(re.search(r"заказ\s+(?:создан|принят|оформлен)|SO-\d+", text, flags=re.I))
    )


def _render(text: str, kb: KnowledgeBase, proof: _Proof, used: list[Edge], question: str) -> str:
    """Сохраняет краткий обоснованный ответ. При противоречии приоритет имеет однозначный вывод из графа."""
    if proof.historical:
        # Не приписываем новой детали исходную комплектацию, а старой — поставщика замены.
        return proof.statement
    claims = _mentions(text, kb)
    outside = claims.difference(n for e in used for n in e)
    if outside:
        # Модель может приписать найденной детали ещё одну замену. Не цитируем такой текст.
        # Для единственного доказанного артикула возвращаем только вывод по направленному пути.
        if (
            len(proof.targets) == 1
            and proof.targets <= claims
            and all(n.startswith("Part:") for n in proof.targets | outside)
            and proof.targets.issubset(v for _, v in proof.edges)
            and not _unsupported(text)
        ):
            return proof.statement
        return ""
    # Повтор количества из заказа не подтверждает остаток и не разрешает покупку.
    # Отбрасываем пересказ целиком и оставляем только вывод из графа.
    pieces = r"(?<![\w-])(\d+)\s*шт(?:ук\w*)?\b"
    echoed = re.findall(pieces, text, re.I)
    if echoed and echoed == re.findall(pieces, question, re.I) and re.search(r"заказ|закаж", question, re.I):
        return proof.statement
    if _unsupported(text):
        return proof.statement if not text or "не найдено" in text.casefold() else ""
    eligible = {n for e in proof.edges for n in e}
    noisy = re.search(r"\n|^\d+[.)]|\*\*|->|→|[.!?]\s|\b(?:не|нет)\b|[а-я]{1,2}-\d|наличи|склад|цен[аыу]", text, re.I)
    if noisy or re.search(r"\b[A-Z]+_[A-Z_]+\b|\b[A-Za-z]+:", text) or len(text.split()) > 22:
        return proof.statement
    if not proof.targets <= claims <= eligible:
        return proof.statement
    # Словарь кодов не видит артикулы без префикса и составные суффиксы.
    # В выводе о детали каждая группа цифр должна принадлежать проверенному коду.
    if any(n.startswith("Part:") for n in proof.targets):
        numbers = [re.search(r"\d+", code)[0] for code in find_codes(text)]
        if re.findall(r"\d+", text) != numbers or re.search(r"\d[A-Z]?[-–‑/][A-Z]", text, re.I):
            return proof.statement

    # Сохраняем утверждение о замене только при доказанном направлении перехода.
    if re.search(r"\b(?:замен|взамен|вместо|аналог|преемник)", text, re.I):
        pair = re.fullmatch(
            r"(?:деталь\s+)?(.+?)\s+(замен[её]на?\s+на|заменяется\s+на|заменяет)\s+"
            r"(?:(?:деталь|артикул)\s+)?(.+?)[.!]?",
            text,
            re.I,
        )
        if pair:
            old, new = (f"Part:{normalize_code(value)}" for value in (pair[1], pair[3]))
            if pair[2].casefold() == "заменяет":
                old, new = new, old
            if new in proof.targets and (old, new) in proof.edges and kb.graph[old][new]["type"] == "REPLACED_BY":
                return text
        return proof.statement

    # В рекомендации по заказу первым должен стоять актуальный артикул.
    parts = [f"Part:{code}" for code in find_codes(text) if code_type(code) == "Part"]
    if len(parts) == 1 and re.search(r"снят|устар", text, re.I):
        return proof.statement
    if parts and parts[0] not in proof.targets and any(n.startswith("Part:") for n in proof.targets):
        return proof.statement
    return text


def _inventory_kind(question: str) -> str | None:
    """Отличает перечень по модели от подбора одной детали, запросов в ERP и статистики."""
    q = " ".join(question.casefold().replace("ё", "е").split())
    items = re.search(
        r"\b(?:(?:детал|запчаст|запасн\w+ част)(?:и|ей)|(?:артикул|узл|компонент)(?:ы|ов)|комплектующ(?:ие|их))\b",
        q,
    )
    assembly = re.search(r"\b(?:комплектаци|состав\b|из чего состоит|что (?:установлено|стоит))", q)
    if not (items or assembly or re.search(r"\b(?:замены|(?:перечень|список) замен)\b", q)):
        return None
    if re.search(
        r"\b(?:цен[ауые]|стоимост|дороже|дешевле|склад|наличи|остат|постав|заказан|заказывал|закажи|оформ|созда|"
        r"отказ|полом|лома|чаще|ошиб|неисправ|из строя|ремонт|обслуживан|при то\b|регламент|"
        r"сколько|отсутств|не\b|кроме|(?:как(?:ую|ой|ая)|одну|один) из\b|(?:номер|артикул) детали\b|"
        r'(?:линейк|семейств|сери)\w*\s*[«"„“])',
        q,
    ):
        return None
    # Обороты времени с предлогом «в» не обозначают местоположение склада.
    q = re.sub(r"\b(?:в настоящее время|(?:на данный|в настоящий) момент|на сегодняшний день)\b", "сейчас", q)
    # Наличие в городе не следует из состава модели. Сочетания «есть в модели»
    # и «есть в комплектации» по-прежнему запрашивают состав оборудования.
    if re.search(r"\b(?:доступн|остал(?:ись|ось)|в продаже|в резерве|можно забрать|город[аеу]?\b)", q):
        return None
    if re.search(r"\b(?:есть|имеются|имеется|продаются|купить|закупить|приобрести|заказать)\b", q):
        places = re.findall(r"\b(?:в|во) (?:(?:штатн|базов|заводск|данн|эт)\w* )?([а-я]+(?:-[а-я]+)*)\b(?!-\d)", q)
        for place in places:
            if not re.match(
                r"модел|состав|комплектаци|руководств|документаци|инструкци|перечн|списк|"
                r"витрин|чиллер|моноблок|устройств|оборудовани|заказ",
                place,
            ):
                return None
    if re.search(r"\b(?:без (?:учета )?|до )замен", q):
        return "installed" if items or assembly else None

    # «Учесть замены» уточняет полный перечень. Вопрос о самих заменах
    # требует только цепочек, даже если нужны именно актуальные замены.
    with_updates = (items or assembly) and re.search(
        r"\b(?:с учетом|после|учитывая|учесть|учти(?:те)?|с поправкой на)(?: [а-я-]+){0,3} замен",
        q,
    )
    changes = re.search(r"\b(?:замен(?:[аыуе]|ой|ами|ах)?\b|заменен|заменили|заменя|снят|устаре[вл]|чем замен)", q)
    if changes and not with_updates:
        if re.search(r"\b(?:установлены|стоят|штатные|комплектаци\w*)\b.+\bи\b", q):
            return "both"
        return "changes"
    if re.search(
        r"\b(?:заказ(?:ать|ывать|[аеу])?|(?:за)?купить|(?:по|за)купать|(?:по|за)купк[иеу]|"
        r"приобрести|приобретать|приобретени[яие])\b",
        q,
    ):
        return "order" if items or assembly else None

    # Явное указание на версию перечня важнее времени просьбы.
    if with_updates or re.search(r"\b(?:актуальн|действующ|текущ)", q):
        return "current"
    if re.search(
        r"\b(?:штатн|заводск|с завода\b|на заводе\b|при выпуске\b|исходн|изначальн|первоначальн|"
        r"базов|руководств|паспорт|были установлены\b)",
        q,
    ):
        return "installed"

    # «Покажи сейчас» само по себе не меняет комплектацию. Учитываем время
    # применения деталей независимо от порядка слов в вопросе.
    now = re.search(r"\b(?:сейчас|теперь|сегодня|ныне)\b", q)
    in_use = re.search(r"\b(?:ставят|ставить|ставим|стоят\b|стоит\b|устанавлива|установлен|использу|применя)", q)
    return "current" if now and in_use else "installed"


def _inventory(question: str, graph: nx.DiGraph, model: str, kind: str, llm: LLMClient) -> Answer:
    """Идём только от HAS_PART данной модели. Соседние модели могут иметь те же узлы."""
    proof: set[Edge] = set()
    rows: dict[str, str] = {}
    for part, edge in sorted(graph[model].items()):
        if edge["type"] != "HAS_PART":
            continue
        if not edge["sources"]:
            return _refuse()
        path = (part,) if kind == "installed" else replacement_path(graph, part)
        if not path:
            return _refuse()
        path = path[path.index(part) :]
        if kind == "changes" and len(path) == 1:
            continue
        proof.add((model, part))
        proof.update(pairwise(path))
        sku = graph.nodes[path[-1]]["name"]
        label = " → ".join(graph.nodes[n]["name"] for n in path) if kind in ("changes", "both") else sku
        components = [v for v, e in graph[part].items() if e["type"] == "IS_A" and e["sources"]]
        if len(components) == 1:
            proof.add((part, components[0]))
            label = f"{graph.nodes[components[0]]['name']} — {label}"
        rows[sku] = label

    facts, used = _numbered(graph, {model}, proof, proof)
    if not rows or not proof.issubset(used):
        return _refuse()
    title = {
        "installed": "Штатные детали по руководству",
        "changes": "Замены от штатной детали до актуальной",
        "both": "Штатные детали и цепочки замен",
        "current": "Актуальные артикулы с учётом замен",
        "order": "Артикулы для заказа с учётом замен",
    }[kind]
    messages = [
        {"role": "system", "content": f"{title}. Перечисли артикулы через запятую. Для замен укажи конечный артикул."},
        {"role": "user", "content": f"Вопрос: {question}\nФакты:\n{facts}"},
    ]
    # Принимаем порядок модели только для полного перечня. Связи и подписи подтверждает граф.
    try:
        order = find_codes(llm.chat(messages, max_tokens=160).content)
    except LLMError:
        order = []
    if set(order) != rows.keys():
        order = list(rows)
    text = f"{graph.nodes[model]['name']}. {title}\n" + "\n".join(f"- {rows[sku]}" for sku in order)
    sources, evidence = _support(graph, used, proof)
    return Answer(text, sources, evidence)


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Находит всю окрестность, выделяет направленные связи и проверяет ответ."""
    graph = kb.graph
    anchors = _mentions(question, kb)
    if not anchors or not anchors.issubset(graph):
        return _refuse()
    edges = _discover(graph, anchors)
    if not edges:
        return _refuse()
    if len(anchors) == 1:
        anchor = next(iter(anchors))
        if graph.nodes[anchor]["type"] == "Model" and (kind := _inventory_kind(question)):
            return _inventory(question, graph, anchor, kind, llm)
    chains = nx.subgraph_view(graph, filter_edge=lambda u, v: graph[u][v]["type"] == "REPLACED_BY")
    parts = {n for e in edges for n in e if graph.nodes[n]["type"] == "Part"}
    for part in sorted(parts):
        edges.update(nx.edge_dfs(chains, part))
    proof = _focus(question, graph, anchors, edges)
    if not proof:
        return _refuse()
    facts, used = _numbered(graph, anchors, edges, proof.edges)
    if not proof.edges.issubset(used):
        return _refuse()

    targets = ", ".join(sorted(proof.targets))
    instruction = (
        "Ответь одним коротким предложением на русском. Без нумерации, рассуждений и стрелок. "
        f"Доказательство в начале списка (число фактов — {len(proof.edges)}). "
        f"Целевые сущности ответа — {targets}. Укажи их точные названия без меток типов. "
        "Для заказа назови конечный артикул по направлению REPLACED_BY. Цены, остатки и оформление доступны только ERP."
    )
    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": f"Вопрос: {question}\nФакты:\n{facts}"},
    ]
    text = _render(llm.chat(messages, max_tokens=80).content.strip(), kb, proof, used, question)
    if not text:
        return _refuse()
    sources, evidence = _support(graph, used, proof.edges)
    if proof.historical and not any(graph.nodes[n]["type"] == "Model" for n in anchors):
        for edge in proof.edges:
            if graph.edges[edge]["type"] == "SUPPLIED_BY":
                sources = sorted(set(sources) | _documents(graph.edges[edge]["sources"]))
    return Answer(text, sources, evidence)


def _map(raw: str) -> str | None:
    """Исключает логические значения и строки с цифрами из множества допустимых целых оценок."""
    try:
        item = json.loads(raw)
    except (ValueError, TypeError, RecursionError):
        return None
    if not isinstance(item, dict):
        return None
    answer, score = item.get("answer"), item.get("score")
    if type(score) is not int or not 0 < score <= 10 or not isinstance(answer, str) or _unsupported(answer):
        return None
    return answer.strip()


def _component_forms(question: str, kb: KnowledgeBase) -> set[str]:
    """Дополняет точный поиск словаря падежными формами названий узлов."""
    found = set()
    for name in kb.vocabulary.get("Component", []):
        words = name.casefold().split()
        # Склоняются согласованное определение и главное слово. Зависимая
        # часть в родительном падеже («испарителя», «оттайки» и т. д.) остаётся неизменной.
        head = 0
        if len(words) > 1 and words[0].endswith(("ый", "ой", "ое", "ий", "ее")):
            stem = re.escape(words[0][:-2])
            words[0] = stem + r"(?:ый|ой|ое|ий|ее|ого|его|ому|ему|ым|им|ом|ем|ые|ие|ых|их|ыми|ими)"
            head = 1
        noun = words[head]
        if noun.endswith("ь"):
            words[head] = re.escape(noun[:-1]) + r"(?:ь|я|ю|ем|е|и|ей|ям|ями|ях)"
        elif noun.endswith(tuple("бвгджзклмнпрстфхцчшщ")):
            words[head] = re.escape(noun) + r"(?:а|у|ом|е|ы|и|ов|ам|ами|ах)?"
        else:
            words[head] = re.escape(noun)
        words[head + 1 :] = map(re.escape, words[head + 1 :])
        if re.search(r"\b" + r"\s+".join(words) + r"\b", question, re.I):
            found.add(f"Component:{name}")
    return found


_MINIMUM = re.compile(r"реже|(?:сам\w+|наиболее) редк|наименее част|наименьш|меньше|миним", re.I)
_MAXIMUM = re.compile(r"чаще|(?:сам\w+|наиболее) част|наибольш|больше|максим|лидер", re.I)
_DISTINCT = re.compile(r"\b(?:разн|различн|уникальн|вид|тип)\w*\s+(?:узл|компонент)", re.I)


def _unsupported_failure_scope(question: str, kb: KnowledgeBase) -> bool:
    """В FAILED нет даты и места выезда. Не подменяем срез общим итогом."""
    if re.search(
        r"\b(?:город|регион|област|район|период|квартал|месяц|недел|сутк|год\b|году\b|года\b|"
        r"сегодня|вчера|зимой|весной|летом|осенью|(?<!-)[12]\d{3}\b|\d{1,2}[./]\d{1,2}\b)",
        question,
        re.I,
    ):
        return True
    # Не заводим отдельный словарь топонимов. После предлога допускаем
    # известные опоры графа и обычные обороты запроса о сводках.
    for match in re.finditer(r"\b(?:в|во|под|из|по|за)\s+([а-яё-]+)\b", question, re.I):
        if re.match(
            r"модел|линейк|сери|уз[ле]|компонент|како|каки|отч[её]т|выезд|данным|сводк|вс[её]|целом|сумме",
            match[1],
            re.I,
        ):
            continue
        tail = question[match.start(1) :].casefold()
        if not any(tail.startswith(name.casefold()) for names in kb.vocabulary.values() for name in names):
            return True
    return False


def _failure_total(question: str, kb: KnowledgeBase, anchors: set[str]) -> tuple[str, set[str], set[str]] | None:
    """Сначала ограничивает выезды по всем опорам и только затем сравнивает частоты."""
    graph = kb.graph
    filters = {graph.nodes[n]["type"]: n for n in anchors}
    if len(filters) != len(anchors) or set(filters) - {"Model", "Component", "ProductLine"}:
        return None  # Несколько значений одного типа требуют уточнения области подсчёта.
    model, component, line = (filters.get(kind) for kind in ("Model", "Component", "ProductLine"))
    counts: Counter[str] = Counter()
    sources: dict[str, set[str]] = {}
    # Если узел указан, можно сравнивать модели. Если указана модель — только её узлы.
    minimum, maximum, distinct = (bool(pattern.search(question)) for pattern in (_MINIMUM, _MAXIMUM, _DISTINCT))
    if minimum + maximum + distinct > 1:
        return None  # Для разных мер нельзя указать один общий итог.
    ranking = minimum or maximum
    by_model = (
        not model
        and ranking
        and re.search(r"модел", question, re.I)
        and (component or not re.search(r"уз[ле]|компонент", question, re.I))
    )
    for u, v, edge in graph.edges(data=True):
        if edge["type"] != "FAILED" or (model and u != model) or (component and v != component):
            continue
        if line and {n for n, e in graph[u].items() if e["type"] == "BELONGS_TO"} != {line}:
            continue
        if not edge.get("sources") or type(edge.get("weight")) is not int or edge["weight"] <= 0:
            return None
        # Учитываем вес каждого направленного ребра один раз, независимо от числа сводок.
        key = u if by_model else v
        counts[key] += edge["weight"]
        sources.setdefault(key, set()).update(edge["sources"])
    if not counts:
        return None
    if distinct or (model and not component and not ranking):
        selected = set(counts)
        value = len(counts) if distinct else counts.total()
        winners = {model or line or component}
    else:
        value = min(counts.values()) if minimum else max(counts.values())
        selected = {key for key, weight in counts.items() if weight == value}
        winners = selected
    chunks = set().union(*(sources[n] for n in selected))
    if not chunks:
        return None
    labels = [graph.nodes[n]["name"] for n in (line, model, component) if n and n not in winners]
    names = {graph.nodes[n]["name"] for n in winners}
    subject = ", ".join([*labels, *sorted(names)])
    measure = "разных узлов" if distinct else "отказов"
    return f"{subject}. Число {measure} — {value}.", names | {str(value)}, chunks


def _aggregate(question: str, totals: list[LineStats]) -> tuple[str, set[str]] | None:
    """Проверяет одну линейку по взвешенным итогам, сохраняя все равные максимумы."""
    if len(totals) != 1:
        return None
    stats = totals[0]
    if find_codes(question) or any(name.casefold() in question.casefold() for name in stats.components):
        return None  # Общий максимум неприменим. Для явных фильтров нужен пересчёт по рёбрам FAILED.
    if re.search(r"снят|производств|устаревш", question, re.I) and stats.retired:
        names = stats.retired
        return f"{stats.name} Сняты с производства {', '.join(sorted(names))}.", names
    if not re.search(r"чаще|часто|наибол|больше|максим|лидер", question, re.I):
        return None
    if not re.search(r"отказ|лома|неисправ|полом", question, re.I):
        return None
    models = bool(re.search(r"модел", question, re.I)) and not re.search(r"уз[ле]|компонент", question, re.I)
    counts = stats.models if models else stats.components
    if not counts:
        return None
    peak = max(counts.values())
    winners = {key for key, value in counts.items() if value == peak}
    group = "моделям" if models else "узлам"
    result = f"{stats.name} Максимум по {group} — {', '.join(sorted(winners))}. Число отказов — {peak}."
    return result, winners | {str(peak)}


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Обрабатывает каждую сводку и объединяет полезные ответы с итогами по линейке без сложения максимумов."""
    asked = [name for kind, name in find_names(question, kb.vocabulary) if kind == "ProductLine"]
    anchors = _mentions(question, kb) | _component_forms(question, kb)
    components = [n.partition(":")[2] for n in anchors if n.startswith("Component:")]
    failures = bool(re.search(r"отказ|лома|неисправ|полом|(?:выш|выход)\w* из строя", question, re.I))
    unavailable = failures and _unsupported_failure_scope(question, kb)
    special = bool(anchors and (_MINIMUM.search(question) or _DISTINCT.search(question)))
    specific = any(n.startswith(("Model:", "Component:")) for n in anchors)
    count = bool(_MAXIMUM.search(question) or re.search(r"част|сколько|число|количеств", question, re.I))
    targeted = failures and (unavailable or special or (specific and count))
    partial = ""
    if targeted and len(components) == 1 and re.search(r"модел", question, re.I):
        # Сводка содержит два отдельных распределения. Пересечение проверяется по FAILED после map.
        partial = (
            f"\nЗадача map: найди число отказов узла «{components[0]}» по запрошенной линейке. "
            "Верни этот частичный факт с положительной оценкой, если он есть в сводке, "
            "даже без разбивки узла по моделям. Модели сравнит следующий этап."
        )
    # Сводка сообщества линейки учитывает также рёбра, пересекающие границу сообщества.
    scoped = {c.community_id for c in kb.communities if any(f"Линейка «{name}»." in c.summary for name in asked)}
    replies, members = [], set()
    for community in kb.communities:
        messages = [
            {
                "role": "system",
                "content": (
                    "По одной сводке дай краткий частичный ответ (answer) и целую оценку полезности (score) 0–10. "
                    "Если нет данных по запрошенной линейке или факту, верни пустую строку и 0. "
                    "Отделяй отказы узлов от итогов по моделям. Учитывай только названную линейку."
                ),
            },
            {"role": "user", "content": f"Вопрос: {question}{partial}\nСводка:\n{community.summary}"},
        ]
        reply = _map(llm.chat(messages, json_schema=MAP_SCHEMA, max_tokens=100).content)
        if scoped and community.community_id not in scoped:
            continue
        if reply and _mentions(reply, kb).issubset(kb.graph):
            replies.append(reply)
            members.update(community.nodes)
    if not replies or not anchors.issubset(kb.graph):
        return _refuse()

    totals, chunks = [], set()
    if targeted:
        result = None if unavailable else _failure_total(question, kb, anchors)
        guide = "Нет подтверждённых данных для указанных условий."
        aggregate = None
        if result:
            canonical, required, chunks = result
            aggregate = canonical, required
            guide = "Итог рассчитан только для условий вопроса."
        scope = "Используй только итог для условий вопроса. Не подменяй его статистикой всей линейки. "
    else:
        totals = [s for s in line_stats(kb.graph, members) if not asked or any(f"«{name}»" in s.name for name in asked)]
        guide = "\n".join(s.describe() for s in totals)
        aggregate = _aggregate(question, totals) if len(asked) == 1 and scoped else None
        scope = "Для сравнения используй готовые итоги по всей линейке. "
    if aggregate:
        guide += "\nПроверенный итог для ответа (приоритет над частичными ответами): " + aggregate[0]
    messages = [
        {
            "role": "system",
            "content": (
                f"Объедини частичные ответы в краткий итог. {scope}"
                "Числа по моделям и узлам — два разреза одних данных, их складывать нельзя. "
                f"При нехватке данных верни «{_REFUSAL}»."
            ),
        },
        {
            "role": "user",
            "content": f"Вопрос: {question}\nЧастичные ответы:\n" + "\n".join(replies) + f"\nИтоги:\n{guide}",
        },
    ]
    text = llm.chat(messages, max_tokens=180).content.strip()
    if targeted and not aggregate:
        return _refuse()
    if aggregate:
        canonical, required = aggregate
        # Сохраняем текст модели, только если он точно передаёт группу и результат целиком.
        entities = _mentions(text, kb)
        numbers = set(re.findall(r"(?<![\w-])\d+(?![\w-])", text))
        if (
            _unsupported(text)
            or not all(term.casefold() in text.casefold() for term in required)
            or (targeted and not {term for term in required if term.isdigit()} <= numbers)
            or (targeted and _DISTINCT.search(question) and not _DISTINCT.search(text))
            or not entities <= _mentions(canonical, kb)
            or not numbers <= required
        ):
            text = canonical
    claims = _mentions(text, kb)
    if _unsupported(text) or not claims.issubset(members | _mentions(guide, kb) | _mentions(question, kb)):
        return _refuse()
    if targeted:
        return Answer(text, sorted(_documents(chunks)), replies)

    # Реальный код может относиться к другому изделию или ошибке. После объединения
    # проверяем направление конкретной связи без дополнительного обращения к модели.
    if find_codes(question) and not asked:
        edges = _discover(kb.graph, anchors)
        proof = _focus(question, kb.graph, anchors, edges)
        if proof:
            eligible = {node for edge in proof.edges for node in edge}
            if not proof.targets <= claims <= eligible:
                return _refuse()
            sources, _ = _support(kb.graph, sorted(proof.edges), proof.edges)
            return Answer(text, sources, replies)

    for stats in totals:
        if re.search(r"снят|замен|производств", question, re.I):
            chunks.update(stats.replacements)
        elif re.search(r"отказ|лома|неисправ|полом", question, re.I):
            chunks.update(stats.reports)
    if not chunks:
        for node in (claims & members) or members:
            chunks.update(kb.graph.nodes[node]["sources"])
    return Answer(text, sorted(_documents(chunks)), replies)
