"""Independent equation expansion, exact tiny-state checks, and tree witnesses.

References: manuscript sections 4/5; Fowler thesis section 5.2.1;
Lucas 2014 eqs. 61-62; Chitty et al. sections 3.2-3.5.
No solver sampling or cloud jobs are performed.
"""
from collections import defaultdict
from itertools import combinations
import hashlib
import json
from pathlib import Path
import time

import benchmark as b
from SteinerTreeProblemQUBO.research.steiner_to_bqm_chordal import complete_sample, chordal_completion


class Polynomial:
    """Independent binary polynomial expansion, without dimod constraint helpers."""
    def __init__(self, variables):
        self.variables = sorted(variables, key=repr)
        self.index = {v:i for i,v in enumerate(self.variables)}
        self.linear = defaultdict(float)
        self.quadratic = defaultdict(float)
        self.offset = 0

    def lin(self, terms, factor=1):
        for var, weight in terms:
            self.linear[self.index[var]] += factor*weight

    def product(self, left, right, factor=1):
        for var, a in left:
            i = self.index[var]
            for other, c in right:
                j = self.index[other]
                if i == j:
                    self.linear[i] += factor*a*c
                else:
                    self.quadratic[min(i,j),max(i,j)] += factor*a*c

    def square(self, terms, factor, constant=0):
        terms = list(terms)
        self.offset += factor*constant*constant
        self.product(terms, terms, factor)
        self.lin(terms, 2*factor*constant)

    def compare(self, model):
        assert set(model.variables) == set(self.variables), "Variable domain mismatch"
        assert model.offset == self.offset, ("offset",model.offset,self.offset)
        for v, value in model.linear.items():
            assert value == self.linear[self.index[v]], ("linear",v,value,self.linear[self.index[v]])
        actual = {tuple(sorted((self.index[u],self.index[v]))):value
                  for (u,v),value in model.quadratic.items() if value}
        expected = {key:value for key,value in self.quadratic.items() if value}
        assert actual == expected, "Quadratic coefficients differ"
        return dict(variables=len(self.variables), couplings=len(actual),
                    all_coefficients_and_offset_equal=True)


def completion(problem, full):
    """Build the paper's minimum-fill completion separately from production code."""
    vertices = [v for v in problem.nodes if v != problem.terminals[0]]
    rank = {v:i for i,v in enumerate(vertices)}
    graph = b.nx.Graph()
    graph.add_nodes_from(vertices)
    graph.add_edges_from((u,v) for u,v,_ in problem.edges if u in rank and v in rank)
    if full:
        graph.add_edges_from(combinations(vertices,2))
    remaining = set(vertices)
    while remaining:
        def score(v):
            neighbors = set(graph[v]) & remaining
            missing = sum(not graph.has_edge(x,y) for x,y in combinations(neighbors,2))
            return missing,len(neighbors),rank[v]
        v = min(remaining,key=score)
        graph.add_edges_from(combinations(set(graph[v]) & remaining,2))
        remaining.remove(v)
    assert b.nx.is_chordal(graph)
    assert all(graph.has_edge(u,v) for u,v,_ in problem.edges if u in rank and v in rank)
    return graph


def ordering_equations(problem, name, penalty):
    root = problem.terminals[0]
    rank = {v:i for i,v in enumerate(problem.nodes)}
    graph = completion(problem, name in ("CO","COL"))
    production, _, _ = chordal_completion(problem, full=name in ("CO","COL"))
    assert {frozenset(e) for e in graph.edges} == {frozenset(e) for e in production.edges}
    def order(u,v):
        u,v = sorted((u,v),key=rank.get)
        return ("x_order",u,v)
    arcs = [(u,v,w) for a,c,w in problem.edges for u,v in ((a,c),(c,a)) if v != root]
    variables = {("e",u,v) for u,v,_ in arcs} | {order(u,v) for u,v in graph.edges}
    poly = Polynomial(variables)
    poly.lin([(("e",u,v),w) for u,v,w in arcs])
    for u,v,_ in arcs:
        if u == root:
            continue
        edge = (("e",u,v),1)
        if rank[u] < rank[v]:
            poly.lin([edge],penalty)
            poly.product([edge],[(order(u,v),1)],-penalty)
        else:
            poly.product([edge],[(order(u,v),1)],penalty)
    for u,v,w in combinations([v for v in problem.nodes if v != root],3):
        if graph.has_edge(u,v) and graph.has_edge(v,w) and graph.has_edge(u,w):
            x,y,z = order(u,v),order(v,w),order(u,w)
            poly.lin([(z,1)],penalty)
            poly.product([(x,1)],[(y,1)],penalty)
            poly.product([(x,1)],[(z,1)],-penalty)
            poly.product([(z,1)],[(y,1)],-penalty)
    for vertex in problem.nodes:
        if vertex == root:
            continue
        q = [(("e",u,v),1) for u,v,_ in arcs if v == vertex]
        s = [(("e",u,v),1) for u,v,_ in arcs if u == vertex]
        if vertex in problem.terminals:
            poly.square(q,penalty,-1)
        else:
            alpha = len(s)+1 if name in ("COL","CHL") else len(problem.nodes)
            poly.square(q,penalty*alpha/2)
            poly.lin(q,-penalty*alpha/2)
            poly.lin(s,penalty)
            poly.product(q,s,-penalty)
    return poly


def chitty_equations(problem, a, c):
    root, *sinks = problem.terminals
    arcs = [(u,v) for u,v,_ in problem.edges for u,v in ((u,v),(v,u))]
    variables = {("x",u,v) for u,v,_ in problem.edges}
    variables |= {(kind,t,u,v) for kind in ("f","z") for t in sinks for u,v in arcs}
    poly = Polynomial(variables)
    poly.lin([(("x",u,v),w) for u,v,w in problem.edges])
    for sink in sinks:
        for vertex in problem.nodes:
            balance = [(("f",sink,u,v),1) for u,v in arcs if v == vertex]
            balance += [(("f",sink,u,v),-1) for u,v in arcs if u == vertex]
            target = -1 if vertex == root else 1 if vertex == sink else 0
            poly.square(balance,a,-target)
        for u,v,_ in problem.edges:
            for start,end in ((u,v),(v,u)):
                poly.square([(("f",sink,start,end),1),(("z",sink,start,end),1),(("x",u,v),-1)],c)
    return poly


def lucas_equations(problem, penalty):
    depth = len(problem.nodes)//2
    vertices = {("depth",v,i) for v in problem.nodes for i in range(depth+1)}
    optional = {("used",v) for v in problem.nodes if v not in problem.terminals}
    edges = {("edge",u,v) for u,v,_ in problem.edges}
    arcs = {("arc",a,c,i) for u,v,_ in problem.edges for a,c in ((u,v),(v,u)) for i in range(1,depth+1)}
    poly = Polynomial(vertices | optional | edges | arcs)
    poly.square([(("depth",v,0),1) for v in problem.nodes],penalty,-1)
    for v in problem.nodes:
        levels = [(("depth",v,i),-1) for i in range(depth+1)]
        if v in problem.terminals:
            poly.square(levels,penalty,1)
        else:
            poly.square([(("used",v),1)]+levels,penalty)
        for i in range(1,depth+1):
            incoming = [(var,-1) for var in arcs if var[2] == v and var[3] == i]
            poly.square([(("depth",v,i),1)] + incoming,penalty)
    for u,v,w in problem.edges:
        directed = [(var,-1) for var in arcs if (var[1],var[2]) in ((u,v),(v,u))]
        poly.square([(("edge",u,v),1)]+directed,penalty)
        for a,c in ((u,v),(v,u)):
            for i in range(1,depth+1):
                arc = ("arc",a,c,i)
                poly.lin([(arc,w+2*penalty)])
                poly.product([(arc,1)],[(("depth",a,i-1),1),(("depth",c,i),1)],-penalty)
    return poly


def witness(problem, name, model, tree):
    if name in b.MODELS[:4]:
        arcs = list(b.nx.bfs_edges(tree,problem.terminals[0]))
        return complete_sample(problem,arcs,full=name in ("CO","COL"),
                               parent_encoding="local" if name in ("COL","CHL") else "fowler")
    if name == "Lucas":
        return b.lucas.witness(problem,tree,model)
    sample = {v:0 for v in model.variables}
    for u,v,_ in problem.edges:
        sample[("x",u,v)] = int(tree.has_edge(u,v))
    for sink in problem.terminals[1:]:
        path = b.nx.shortest_path(tree,problem.terminals[0],sink)
        for u,v in zip(path,path[1:]):
            sample[("f",sink,u,v)] = 1
        for u,v,_ in problem.edges:
            for a,c in ((u,v),(v,u)):
                sample[("z",sink,a,c)] = sample[("x",u,v)]-sample[("f",sink,a,c)]
    return sample


def check(problem, name, penalty, coefficients, tree, optimum):
    if name in b.MODELS[:4]:
        model = b.legacy.build(problem,name,penalty)
        independent = ordering_equations(problem,name,penalty)
        if name == "CO":
            from SteinerTreeProblemQUBO.AlexFowler.steiner_to_bqm_alex import steiner_to_bqm_ordering
            other = steiner_to_bqm_ordering(problem,penalty)
            other.remove_interactions_from([pair for pair,value in other.quadratic.items() if not value])
            assert other.is_equal(model)
    elif name == "Chitty":
        a,c = coefficients
        model = b.steiner_to_bqm_chitty(problem,a,c)
        independent = chitty_equations(problem,a,c)
        assert model.num_variables == len(problem.edges)*(4*len(problem.terminals)-3)
    else:
        model = b.lucas.build(problem,penalty)
        independent = lucas_equations(problem,penalty)
    result = independent.compare(model)
    state = witness(problem,name,model,tree)
    assert set(state) == set(model.variables)
    assert model.energy(state) == optimum
    assert b.decode(problem,name,state) == (True,optimum)
    assert b.objective(problem,name,state) == optimum
    result["optimal_tree_witness_energy_and_decoding_match"] = True
    return model,result


def main():
    started = time.perf_counter()
    records = []
    for case_id,(case,ref) in b.cases().items():
        problem = b.legacy.problem_of(case)
        penalty = b.legacy.upper_bound(problem)[0]+1
        tree = b.nx.Graph()
        tree.add_weighted_edges_from(ref["tree_edges"])
        weight_file = b.HERE / "weights" / f"{case_id}.json"
        coefficients = b.read(weight_file)["weights"] if weight_file.exists() else [penalty,penalty]
        for name in b.MODELS:
            _,result = check(problem,name,penalty,coefficients,tree,ref["optimum"])
            records.append(dict(instance=case_id,model=name,**result,
                                chitty_weight_source="saved" if weight_file.exists() else "safe default; calibration not run"))
        print(f"Verified equations and optimum witnesses: {case_id}",flush=True)
    tiny = []
    for edges,terminals in [([('0','1',2),('1','2',3)],['0','2']),
                             ([('0','1',2),('1','2',3),('0','2',7)],['0','2']),
                             ([('0','1',2),('1','2',3)],['0','1','2'])]:
        problem = b.legacy.SteinerTree(['0','1','2'],edges,terminals)
        cost = b.legacy.exact_subset(problem)
        graph = b.legacy.graph_of(problem)
        tree = b.nx.minimum_spanning_tree(graph)
        for name in b.MODELS:
            model,result = check(problem,name,11,[11,11],tree,cost)
            samples = b.dimod.ExactSolver().sample(model)
            assert min(samples.record.energy) == cost
            # Integer objective vector checks every state's penalty, including
            # deliberately invalid assignments, without uint8 accumulation.
            labels = list(samples.variables)
            linear = b.np.zeros(len(labels),dtype=b.np.int64)
            for i,var in enumerate(labels):
                state = {var:1}
                linear[i] = b.objective(problem,name,state)
            values = samples.record.sample.astype(b.np.int64) @ linear
            penalties = samples.record.energy-values
            assert b.np.min(penalties) >= 0
            for index in b.np.flatnonzero(penalties == 0):
                state = dict(zip(labels,map(int,samples.record.sample[index])))
                if name == "Chitty":
                    subgraph = b.nx.Graph()
                    subgraph.add_nodes_from(problem.terminals)
                    subgraph.add_edges_from((u,v) for u,v,_ in edges if state[("x",u,v)])
                    assert set(terminals) <= b.nx.node_connected_component(subgraph,terminals[0])
                else:
                    assert b.decode(problem,name,state)[0]
            tiny.append(dict(model=name,edges=len(edges),terminals=len(terminals),states=len(samples),
                             optimum=cost,minimum_energy_matches=True,all_penalties_nonnegative=True,
                             zero_penalty_implies_native_feasibility=True))
    report = dict(passed=True, solver_instance_count=51, models=list(b.MODELS),
                  coefficient_comparisons=len(records), optimal_tree_witnesses=len(records),
                  exhaustive_state_count=sum(r["states"] for r in tiny),tiny_checks=tiny,
                  results=records,wall_seconds=time.perf_counter()-started,
                  audit_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  limits=["Finite-instance implementation audit, not a formal universal correctness proof",
                          "Chitty penalty calibration is a legacy bounded adaptation of published section 3.7",
                          "Fowler uses the manuscript's common P=U+1, not thesis default (n-1)*maxcost+1"])
    b.save(b.HERE / "formulation_audit.json",report)
    print(f"PASS: {len(records)} exact coefficient comparisons; {report['exhaustive_state_count']} tiny states",flush=True)


if __name__ == "__main__":
    main()
