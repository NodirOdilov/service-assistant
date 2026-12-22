"""Ориентированный граф с источниками и весами по числу разных фрагментов (FR-2)."""

from collections import defaultdict

import networkx as nx

from assistant.infra.schemas import Entity, ExtractionResult, Relation


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединяет данные источников и один раз разрешает каждую пару встречных замен."""
    nodes: dict[Entity, set[str]] = defaultdict(set)
    edges: dict[Relation, set[str]] = defaultdict(set)
    for result in results:
        for entity in result.entities:
            nodes[entity].add(result.chunk_id)
        for rel in result.relations:
            if rel.matches_schema() and rel.subject != rel.object:
                nodes[rel.subject].add(result.chunk_id)
                nodes[rel.object].add(result.chunk_id)
                edges[rel].add(result.chunk_id)

    graph = nx.DiGraph(conflicts=0)
    for node in sorted(nodes, key=lambda e: e.node_id):
        graph.add_node(node.node_id, type=node.type, name=node.name, sources=sorted(nodes[node]))
    for rel in sorted(edges, key=lambda r: (r.subject.node_id, r.object.node_id)):
        source, target = rel.subject.node_id, rel.object.node_id
        chunks = edges[rel]
        if rel.type == "REPLACED_BY":
            reverse = edges.get(Relation(rel.object, rel.type, rel.subject))
            if reverse:
                if source < target:
                    graph.graph["conflicts"] += 1
                if len(chunks) <= len(reverse):
                    continue
        graph.add_edge(source, target, type=rel.type, weight=len(chunks), sources=sorted(chunks))
    return graph
