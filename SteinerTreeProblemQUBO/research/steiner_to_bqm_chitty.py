"""Chitty et al.'s multicommodity-flow Steiner QUBO, sections 3.2–3.5."""

import math

import dimod


def steiner_to_bqm_chitty(problem, balance_weight, capacity_weight, *, use_slacks=True):
    """Return the binary QUBO with one flow commodity per nonroot terminal.

    With use_slacks=False, replace each capacity square by its minimum
    over the binary slack: f * (1 - x).
    """
    if any(not math.isfinite(w) or w <= 0 for w in (balance_weight, capacity_weight)):
        raise ValueError("Penalty weights must be finite and positive")
    root, *sinks = problem.terminals
    bqm = dimod.BinaryQuadraticModel("BINARY")
    incident = {node: [] for node in problem.nodes}
    for u, v, cost in problem.edges:
        edge = ("x", u, v)
        bqm.add_variable(edge, cost)
        incident[u].append(v)
        incident[v].append(u)

    for sink in sinks:
        for node, neighbors in incident.items():
            terms = []
            for neighbor in neighbors:
                terms.append((("f", sink, neighbor, node), 1))
                terms.append((("f", sink, node, neighbor), -1))
            target = int(node == sink) - int(node == root)
            bqm.add_linear_equality_constraint(terms, balance_weight, -target)
        for u, v, _ in problem.edges:
            edge = ("x", u, v)
            for start, end in ((u, v), (v, u)):
                flow = ("f", sink, start, end)
                if use_slacks:
                    slack = ("z", sink, start, end)
                    bqm.add_linear_equality_constraint(
                        [(flow, 1), (slack, 1), (edge, -1)], capacity_weight, 0)
                else:
                    bqm.add_linear(flow, capacity_weight)
                    bqm.add_quadratic(flow, edge, -capacity_weight)
    return bqm
