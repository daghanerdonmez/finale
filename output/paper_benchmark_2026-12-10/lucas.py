"""Lucas (2014), section 8.2, equations 61-62, B=1.

Free root and depth floor(n/2), as published; fixing the root would invalidate
this depth bound. No degree bound or log encoding from the preceding MST model.
"""
import dimod


def build(problem, penalty):
    depth = len(problem.nodes) // 2
    bqm = dimod.BinaryQuadraticModel({}, {}, 0, dimod.BINARY)
    terminals = set(problem.terminals)
    neighbors = {v: [] for v in problem.nodes}
    for u, v, _ in problem.edges:
        neighbors[u].append(v)
        neighbors[v].append(u)

    def square(terms, constant=0):
        bqm.add_linear_equality_constraint(terms, penalty, constant)

    square([(("depth", v, 0), 1) for v in problem.nodes], -1)
    for v in problem.nodes:
        terms = [(("depth", v, i), 1) for i in range(depth + 1)]
        if v in terminals:
            square(terms, -1)
        else:
            square(terms + [(("used", v), -1)])
        for i in range(1, depth + 1):
            square([(("depth", v, i), 1)] + [(("arc", u, v, i), -1) for u in neighbors[v]])
    for u, v, cost in problem.edges:
        square([(("edge", u, v), 1)] +
               [(("arc", a, b, i), -1) for a, b in ((u, v), (v, u)) for i in range(1, depth + 1)])
        for a, b in ((u, v), (v, u)):
            for i in range(1, depth + 1):
                arc = ("arc", a, b, i)
                bqm.add_linear(arc, 2*penalty + cost)
                bqm.add_quadratic(arc, ("depth", a, i-1), -penalty)
                bqm.add_quadratic(arc, ("depth", b, i), -penalty)
    return bqm


def witness(problem, tree, bqm):
    """Encode a tree from a center so its depth fits the published bound."""
    import networkx as nx
    root = nx.center(tree)[0]
    distances = nx.single_source_shortest_path_length(tree, root)
    state = {v: 0 for v in bqm.variables}
    for v, depth in distances.items():
        state[("depth", v, depth)] = 1
        if ("used", v) in state:
            state[("used", v)] = 1
    for u, v, _ in problem.edges:
        if tree.has_edge(u, v):
            state[("edge", u, v)] = 1
            a, b = (u, v) if distances[u] < distances[v] else (v, u)
            state[("arc", a, b, distances[b])] = 1
    return state
