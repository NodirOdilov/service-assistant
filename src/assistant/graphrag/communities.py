"""Разбиение взвешенного графа и сводки по подтверждённым фактам (FR-3)."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Фиксирует порядок добавления вершин для обхода по методу Лувена и нумерации сообществ."""
    view = nx.Graph()
    view.add_nodes_from(sorted(graph))
    for u, v in sorted(graph.edges):
        view.add_edge(u, v, weight=graph[u][v]["weight"])
    groups = nx.community.louvain_communities(view, weight="weight", seed=7) if view.size() else [{n} for n in view]
    return [Community(i, nodes) for i, nodes in enumerate(sorted(sorted(group) for group in groups))]


@dataclass
class LineStats:
    """Группы фактов могут охватывать несколько сообществ. Каждая модель учитывается один раз."""

    name: str
    models: Counter[str] = field(default_factory=Counter)
    components: Counter[str] = field(default_factory=Counter)
    retired: set[str] = field(default_factory=set)
    reports: set[str] = field(default_factory=set)
    replacements: set[str] = field(default_factory=set)

    def describe(self) -> str:
        def ranking(counts: Counter[str]) -> str:
            return ", ".join(f"{key} — {value}" for key, value in counts.most_common())

        rows = [self.name]
        if self.components:
            rows.extend(
                [
                    f"Всего отказов {self.components.total()}. По узлам {ranking(self.components)}.",
                    f"По моделям {ranking(self.models)}.",
                ]
            )
        if self.retired:
            rows.append(f"Из штатных деталей сняты с производства {', '.join(sorted(self.retired))}.")
        return " ".join(rows)


def line_stats(graph: nx.DiGraph, members: Iterable[str]) -> list[LineStats]:
    """Относит каждое ребро FAILED к сообществу соответствующей линейки, даже на границе сообществ.

    Если принадлежность к линейке не установлена однозначно, статистика модели хранится отдельно.
    Снятая с производства деталь учитывается один раз на линейку при наличии исходного ребра HAS_PART.
    """
    members = set(members)
    groups: dict[str, LineStats] = {}
    for model, node in sorted(graph.nodes(data=True)):
        if node["type"] != "Model":
            continue
        lines = [n for n, edge in graph[model].items() if edge["type"] == "BELONGS_TO"]
        owner = lines[0] if len(lines) == 1 else model
        if owner not in members:
            continue
        label = f"Линейка «{graph.nodes[owner]['name']}»." if owner != model else f"Модель {node['name']}."
        stats = groups.setdefault(owner, LineStats(label))
        membership = graph[model][owner]["sources"] if owner != model else []
        for target, edge in sorted(graph[model].items()):
            name = graph.nodes[target]["name"]
            if edge["type"] == "FAILED":
                stats.components[name] += edge["weight"]
                stats.models[node["name"]] += edge["weight"]
                stats.reports.update(membership, edge["sources"])
            elif edge["type"] == "HAS_PART":
                for successor in graph[target].values():
                    if successor["type"] == "REPLACED_BY":
                        stats.retired.add(name)
                        stats.replacements.update(membership, edge["sources"], successor["sources"])
    return [s for s in groups.values() if s.components or s.retired]


_RELATIONS = {
    "HAS_PART": "содержит деталь",
    "INDICATES": "указывает на узел",
    "BELONGS_TO": "входит в линейку",
    "IS_A": "соответствует узлу",
    "FIXED_BY": "устраняется по регламенту",
    "REPLACED_BY": "заменена на",
    "SUPPLIED_BY": "поставляет компания",
}


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Составляет сводку из дословных утверждений и рассчитанных показателей."""
    totals = [group.describe() for group in line_stats(graph, community.nodes)]
    internal = graph.subgraph(community.nodes)
    edges = sorted(internal.edges, key=lambda e: (-graph.edges[e]["weight"], e))
    facts = []
    for u, v in edges:
        relation = graph[u][v]["type"]
        if relation in _RELATIONS:
            facts.append(f"{graph.nodes[u]['name']} {_RELATIONS[relation]} «{graph.nodes[v]['name']}».")
    if not facts:
        facts = ["В сообществе встречаются " + ", ".join(graph.nodes[n]["name"] for n in community.nodes) + "."]
    prompt = (
        "Составь краткую сводку сообщества из 3–6 самых информативных предложений списка. "
        "Цитируй дословно по одному предложению на строку, без нумерации. "
        "Статистику по всей линейке повторять не нужно, она уже подсчитана.\n" + "\n".join(totals + facts)
    )
    response = llm.chat([{"role": "user", "content": prompt}], max_tokens=220)
    selected = list(
        dict.fromkeys(row.strip("- *") for row in response.content.splitlines() if row.strip("- *") in facts)
    )
    # Сохраняем только целые утверждения. Если цитату не удалось проверить, берём рёбра с наибольшим весом.
    summary = ""
    for sentence in totals + (selected or facts[:3]):
        if len(summary.split()) + len(sentence.split()) <= 150:
            summary = (summary + " " + sentence).strip()
    return summary
