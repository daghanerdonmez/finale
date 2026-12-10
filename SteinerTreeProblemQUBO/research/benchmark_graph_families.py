"""Reproducible Fowler/chordal study for the October 2026 presentation.

Run from repository root with venv/bin/python -m
SteinerTreeProblemQUBO.research.benchmark_graph_families --stage STAGE.
All new outputs are isolated in output/chordal_experiments_2026-10-17.
No parent-coefficient or encoding changes: chordal uses parent_encoding=fowler.
"""
import argparse
from collections import defaultdict
import hashlib
import importlib.metadata
from itertools import combinations
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import random
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import dimod
import networkx as nx
import numpy as np

from SteinerTreeProblemQUBO.SteinerTree import SteinerTree
from SteinerTreeProblemQUBO.AlexFowler.steiner_to_bqm_alex import steiner_to_bqm_ordering
from .steiner_to_bqm_chordal import chordal_completion, complete_sample, steiner_to_bqm_chordal

OUT = Path("output/chordal_experiments_2026-10-17")
FAMILIES = ("ktree2", "ktree4", "grid_narrow", "grid_square", "regular3", "regular4", "er_sparse", "er_dense")
MODELS = ("fowler", "chordal")


def append(stage, row):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / (stage + ".jsonl")).open("a") as stream:
        stream.write(json.dumps(row, sort_keys=True) + "\n")


def load(stage):
    path = OUT / (stage + ".jsonl")
    return [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []


def generate(family, requested_n, seed, fraction=0.3):
    token = f"{family}_{requested_n}_{seed}_{fraction}"
    rng_seed = int(hashlib.sha256(token.encode()).hexdigest()[:8], 16)
    rng = random.Random(rng_seed)
    n = requested_n
    if family.startswith("ktree"):
        k = int(family[5:])
        g = nx.complete_graph(k + 1)
        cliques = list(combinations(range(k + 1), k))
        for v in range(k + 1, n):
            clique = rng.choice(cliques)
            g.add_edges_from((v, u) for u in clique)
            cliques.extend(tuple(sorted((v,) + c)) for c in combinations(clique, k - 1))
    elif family.startswith("grid"):
        rows = 2 if family == "grid_narrow" else max(2, math.isqrt(n))
        cols = max(2, round(n / rows))
        g = nx.convert_node_labels_to_integers(nx.grid_2d_graph(rows, cols))
    elif family.startswith("regular"):
        degree = int(family[7:])
        if degree * n % 2:
            n += 1
        for attempt in range(1000):
            g = nx.random_regular_graph(degree, n, seed=(rng_seed + attempt) % (2**32))
            if nx.is_connected(g):
                break
        else:
            raise RuntimeError("Could not generate connected regular graph")
    elif family.startswith("er"):
        m = min(n * (n - 1) // 2, 2 * n if family == "er_sparse" else round(0.3 * n * (n - 1) / 2))
        m = max(n - 1, m)
        for attempt in range(10000):
            g = nx.gnm_random_graph(n, m, seed=(rng_seed + attempt) % (2**32))
            if nx.is_connected(g):
                break
        else:
            raise RuntimeError("Could not generate connected G(n,m)")
    elif family == "tree":
        g = nx.random_tree(n, seed=rng_seed)
    elif family == "complete":
        g = nx.complete_graph(n)
    else:
        raise ValueError(family)
    g.add_nodes_from(range(len(g)))
    n = len(g)
    edges = [(str(u), str(v), rng.randint(1, 10)) for u, v in sorted(tuple(sorted(e)) for e in g.edges)]
    terminals = rng.sample(range(n), max(2, round(fraction * n)))
    terminals.sort()  # deterministic shared root: smallest selected terminal
    problem = SteinerTree([str(v) for v in range(n)], edges, [str(v) for v in terminals])
    return problem, dict(id=token, family=family, requested_n=requested_n, n=n, seed=seed,
                         terminal_fraction=fraction, rng_seed=rng_seed)


def save_instance(problem, meta):
    path = OUT / "instances" / (meta["id"] + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(**meta, nodes=problem.nodes, edges=problem.edges, terminals=problem.terminals), indent=1))


def graph_of(problem):
    g = nx.Graph()
    g.add_nodes_from(problem.nodes)
    g.add_weighted_edges_from(problem.edges)
    return g


def upper_bound(problem):
    tree = nx.minimum_spanning_tree(graph_of(problem))
    terminals = set(problem.terminals)
    while True:
        leaves = [v for v in tree if tree.degree(v) <= 1 and v not in terminals]
        if not leaves:
            return int(tree.size(weight="weight")), tree
        tree.remove_nodes_from(leaves)


def decode(problem, sample):
    root = problem.terminals[0]
    graph = nx.DiGraph()
    graph.add_node(root)
    cost = 0
    for u, v, w in problem.edges:
        for a, b in ((u, v), (v, u)):
            if sample.get(("e", a, b), 0):
                graph.add_edge(a, b)
                cost += w
    valid = (set(problem.terminals) <= set(graph) and nx.is_arborescence(graph)
             and graph.in_degree(root) == 0)
    return bool(valid), cost


def build(problem, name, penalty):
    bqm = (steiner_to_bqm_ordering(problem, penalty) if name == "fowler" else
           steiner_to_bqm_chordal(problem, penalty, parent_encoding="fowler"))
    bqm.remove_interactions_from([pair for pair, bias in bqm.quadratic.items() if bias == 0])
    return bqm


def size_counts(problem):
    start = time.perf_counter()
    h, order, width = chordal_completion(problem)
    completion_seconds = time.perf_counter() - start
    root = problem.terminals[0]
    terminals = set(problem.terminals)
    incoming = defaultdict(list)
    outgoing = defaultdict(list)
    arc_count = edge_order = original_nonroot = 0
    for u, v, _ in problem.edges:
        original_nonroot += int(root not in (u, v))
        for a, b in ((u, v), (v, u)):
            if b == root:
                continue
            arc = (a, b)
            incoming[b].append(arc)
            outgoing[a].append(arc)
            arc_count += 1
            edge_order += int(a != root)
    # Unique e-e pairs after collecting all parent terms. Positive same-head
    # pairs and negative incoming/outgoing pairs are disjoint; reverse-arc
    # pairs at two nonterminals must be counted only once.
    parent_pairs = set()
    for v in problem.nodes:
        if v == root:
            continue
        parent_pairs.update(frozenset(pair) for pair in combinations(incoming[v], 2))
        if v not in terminals:
            parent_pairs.update(frozenset((e, f)) for e in outgoing[v] for f in incoming[v])
    later = set(order)
    triangles = 0
    for v in order:
        degree = len(set(h[v]) & later)
        triangles += degree * (degree - 1) // 2
        later.remove(v)
    n = len(problem.nodes)
    full_x = math.comb(n - 1, 2)
    full_tri = math.comb(n - 1, 3)
    common = len(parent_pairs) + edge_order
    counts = dict(edges=len(problem.edges), terminals=len(terminals), root=root,
                  fill_edges=h.number_of_edges() - original_nonroot,
                  chordal_edges=h.number_of_edges(), chordal_triangles=triangles,
                  elimination_width=width, completion_seconds=completion_seconds,
                  fowler_variables=arc_count + full_x,
                  chordal_variables=arc_count + h.number_of_edges(),
                  fowler_couplings=common + 3 * full_tri,
                  chordal_couplings=common + 3 * triangles,
                  fowler_order_variables=full_x, chordal_order_variables=h.number_of_edges())
    return counts


def exact_subset(problem):
    graph = graph_of(problem)
    terminals = set(problem.terminals)
    optional = [v for v in problem.nodes if v not in terminals]
    best, _ = upper_bound(problem)
    for mask in range(1 << len(optional)):
        nodes = terminals | {v for i, v in enumerate(optional) if mask >> i & 1}
        sub = graph.subgraph(nodes)
        if nx.is_connected(sub):
            best = min(best, int(nx.minimum_spanning_tree(sub).size(weight="weight")))
    return best


def flow_reference(problem, limit=5):
    import gurobipy as gp
    env = gp.Env(params={"OutputFlag": 0})
    model = gp.Model(env=env)
    model.Params.Threads = 1
    model.Params.TimeLimit = limit
    root = problem.terminals[0]
    terminals = set(problem.terminals)
    demand = len(terminals) - 1
    x = model.addVars(len(problem.edges), vtype=gp.GRB.BINARY)
    flow = model.addVars(len(problem.edges), 2, lb=0, ub=demand)
    balance = {v: gp.LinExpr() for v in problem.nodes}
    for i, (u, v, _) in enumerate(problem.edges):
        model.addConstr(flow[i, 0] + flow[i, 1] <= demand * x[i])
        balance[u] += flow[i, 1] - flow[i, 0]
        balance[v] += flow[i, 0] - flow[i, 1]
    for v in problem.nodes:
        model.addConstr(balance[v] == (-demand if v == root else int(v in terminals)))
    model.setObjective(gp.quicksum(w * x[i] for i, (_, _, w) in enumerate(problem.edges)))
    model.optimize()
    record = dict(status=int(model.Status), seconds=float(model.Runtime),
                  optimum=float(model.ObjVal) if model.Status == gp.GRB.OPTIMAL else None,
                  incumbent=float(model.ObjVal) if model.SolCount else None,
                  bound=float(model.ObjBound))
    model.dispose()
    env.dispose()
    return record


def exact_qubo(problem, name, penalty, limit=4, threads=1, log_path=None):
    import gurobipy as gp
    bqm = build(problem, name, penalty)
    env = gp.Env(params={"OutputFlag": 0})
    model = gp.Model(env=env)
    model.Params.Threads = threads
    model.Params.TimeLimit = gp.GRB.INFINITY if limit is None else limit
    model.Params.MIPGap = 0
    model.Params.MIPGapAbs = 0
    if log_path is not None:
        model.Params.LogToConsole = 0
        model.Params.OutputFlag = 1
        model.Params.LogFile = str(log_path)
    labels = list(bqm.variables)
    x = {v: model.addVar(vtype=gp.GRB.BINARY) for v in labels}
    objective = gp.QuadExpr(float(bqm.offset))
    objective += gp.quicksum(float(b) * x[v] for v, b in bqm.linear.items())
    objective += gp.quicksum(float(b) * x[u] * x[v] for (u, v), b in bqm.quadratic.items())
    model.setObjective(objective)
    model.optimize()
    record = dict(status=int(model.Status), seconds=float(model.Runtime), bound=float(model.ObjBound),
                  time_limit_seconds=limit, threads=threads, mip_gap=float(model.MIPGap) if model.SolCount else None)
    if model.SolCount:
        sample = {v: round(x[v].X) for v in labels}
        valid, cost = decode(problem, sample)
        record.update(energy=float(bqm.energy(sample)), feasible=valid, cost=cost)
        if log_path is not None:
            sample_path = Path(log_path).with_suffix(".sample.json")
            sample_path.write_text(json.dumps(dict(variables=[list(v) for v in labels],
                                                   values=[sample[v] for v in labels],
                                                   energy=record["energy"], cost=cost,
                                                   feasible=valid), indent=1))
            record["sample_file"] = str(sample_path)
    model.dispose()
    env.dispose()
    return record


def stage_correctness():
    done = {r["id"] for r in load("correctness")}
    families = ("ktree2", "grid_square", "regular3", "er_sparse", "tree", "complete")
    for n in (6, 8, 10, 12):
        for family in families:
            for seed in range(2):
                p, meta = generate(family, n, seed)
                if meta["id"] in done:
                    continue
                save_instance(p, meta)
                optimum = exact_subset(p)
                upper, tree = upper_bound(p)
                penalty = upper + 1
                counts = size_counts(p)
                row = dict(**meta, optimum=optimum, penalty=penalty, models={})
                for name in MODELS:
                    bqm = build(p, name, penalty)
                    assert bqm.num_variables == counts[name + "_variables"]
                    assert bqm.num_interactions == counts[name + "_couplings"]
                    sample = complete_sample(p, list(nx.bfs_edges(tree, p.terminals[0])),
                                             full=(name == "fowler"), parent_encoding="fowler")
                    assert decode(p, sample) == (True, upper)
                    assert abs(bqm.energy(sample) - upper) < 1e-7
                    invalid = dict.fromkeys(bqm.variables, 0)
                    assert bqm.energy(invalid) > 0
                    exact = exact_qubo(p, name, penalty)
                    exact["proven_match"] = (exact["status"] == 2 and exact.get("feasible", False)
                                             and exact.get("cost") == optimum
                                             and abs(exact.get("energy", -1) - optimum) < 1e-6)
                    if exact["status"] == 2 and not exact["proven_match"]:
                        raise AssertionError((meta, name, exact, optimum))
                    row["models"][name] = exact
                append("correctness", row)
                print("correctness", meta["id"], {m: row["models"][m]["status"] for m in MODELS}, flush=True)


def stage_correctness_unlimited():
    """Finish only uncertified cases; retain the initial results and solver logs."""
    import shutil
    original = OUT / "correctness.jsonl"
    backup = OUT / "correctness_initial_4s.jsonl"
    if not backup.exists():
        shutil.copy2(original, backup)
    rows = load("correctness")
    log_dir = OUT / "correctness_unlimited_logs"
    log_dir.mkdir(exist_ok=True)
    for row in rows:
        data = json.loads((OUT / "instances" / (row["id"] + ".json")).read_text())
        problem = SteinerTree(data["nodes"], [tuple(e) for e in data["edges"]], data["terminals"])
        optimum = exact_subset(problem)
        assert optimum == row["optimum"]
        for name in MODELS:
            if row["models"][name]["proven_match"]:
                continue
            print("START unlimited", row["id"], name, "reference", optimum, flush=True)
            log_path = log_dir / (row["id"] + "_" + name + ".log")
            result = exact_qubo(problem, name, row["penalty"], limit=None, threads=4, log_path=log_path)
            result["proven_match"] = (result["status"] == 2 and result.get("feasible", False)
                                      and result.get("cost") == optimum
                                      and abs(result.get("energy", -1) - optimum) < 1e-6
                                      and abs(result["bound"] - optimum) < 1e-6)
            append("correctness_unlimited", dict(id=row["id"], model=name, optimum=optimum, **result))
            if not result["proven_match"]:
                raise AssertionError((row["id"], name, result, optimum))
            row["models"][name] = result
            temp = original.with_suffix(".jsonl.tmp")
            temp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
            temp.replace(original)
            print("PROVEN unlimited", row["id"], name, "cost", result["cost"],
                  "bound", result["bound"], "seconds", result["seconds"], flush=True)
    assert all(r["models"][name]["proven_match"] for r in rows for name in MODELS)
    print("ALL CERTIFIED", {name: sum(r["models"][name]["proven_match"] for r in rows) for name in MODELS}, flush=True)


def stage_size():
    done = {r["id"] for r in load("size")}
    for n in (20, 40, 80, 160):
        families = FAMILIES + ("tree", "complete")
        for family in families:
            repeats = 1 if family == "complete" else 10
            for seed in range(repeats):
                p, meta = generate(family, n, seed)
                if meta["id"] in done:
                    continue
                save_instance(p, meta)
                counts = size_counts(p)
                # Direct construction independently checks the exact counting
                # method at n <= 40; large models need not be materialized.
                checked = n <= 40 and seed == 0
                if checked:
                    for name in MODELS:
                        bqm = build(p, name, upper_bound(p)[0] + 1)
                        assert (bqm.num_variables, bqm.num_interactions) == (counts[name + "_variables"], counts[name + "_couplings"])
                append("size", dict(**meta, **counts, counts_checked_against_bqm=checked))
            print("size", family, n, flush=True)


def energy_audit(bqm, seed=0):
    import openjij
    labels = list(bqm.variables)
    indexed = bqm.relabel_variables({v: i for i, v in enumerate(labels)}, inplace=False)
    q, offset = indexed.to_qubo()
    oj_model = openjij.BinaryQuadraticModel.from_qubo(q, offset=offset)
    rng = random.Random(seed)
    errors = []
    for _ in range(20):
        sample = {i: rng.randrange(2) for i in range(len(labels))}
        direct = offset + sum(b * sample[u] * sample[v] for (u, v), b in q.items())
        expected = indexed.energy(sample)
        errors.extend((abs(expected - direct), abs(float(oj_model.energy(sample)) - expected)))
    assert max(errors) < 1e-6, max(errors)
    return indexed, max(errors)


def sa_run(problem, bqm, solver, optimum, seed, sweeps=1000, seconds=0.3, min_reads=10):
    import neal
    import openjij
    labels = list(bqm.variables)
    indexed, audit_error = energy_audit(bqm, seed)
    beta = [float(v) for v in neal.default_beta_range(indexed)]
    assert 0 < beta[0] < beta[1] < 1e8
    sampler = openjij.SASampler() if solver == "openjij_sa" else neal.SimulatedAnnealingSampler()
    records = []
    spent = 0.0
    wall = time.perf_counter()
    fixed_records = []
    while len(fixed_records) < min_reads or spent < seconds:
        if len(records) >= 5000:
            break
        in_fixed = len(fixed_records) < min_reads
        read_index = len(fixed_records) if in_fixed else min_reads + len(records)
        run_seed = (seed + read_index * 104729) % (2**31 - 1)
        start = time.perf_counter()
        if solver == "openjij_sa":
            response = sampler.sample(indexed, num_reads=1, num_sweeps=sweeps,
                                      beta_min=beta[0], beta_max=beta[1], seed=run_seed)
        else:
            response = sampler.sample(indexed, num_reads=1, num_sweeps=sweeps,
                                      beta_range=beta, seed=run_seed)
        duration = time.perf_counter() - start
        if not in_fixed:
            spent += duration
        state = response.first.sample
        energy = float(indexed.energy(state))
        error = abs(energy - float(response.first.energy))
        assert error < 1e-6, (solver, error)
        sample = {v: int(state[i]) for i, v in enumerate(labels)}
        valid, cost = decode(problem, sample)
        assert not (valid and optimum is not None and cost < optimum - 1e-6)
        penalty = energy - cost
        assert penalty >= -1e-6
        if abs(penalty) < 1e-6:
            assert valid
        target = fixed_records if in_fixed else records
        target.append(dict(seed=run_seed, feasible=valid, cost=cost,
                           energy=energy, zero_penalty=abs(penalty) < 1e-6,
                           seconds=duration, energy_error=error))
    return dict(reads=records, fixed_reads=fixed_records, seconds=spent,
                elapsed_including_checks=time.perf_counter() - wall,
                budget_seconds=seconds, fixed_read_count=min_reads, sweep_count=sweeps,
                beta_range=beta, energy_audit_max_error=audit_error,
                seed_policy="one distinct deterministic seed per read",
                cap_reached=len(records) == 5000)


def stage_sa():
    import neal
    import openjij
    # Warm both implementations before timing; no other experiment runs in parallel.
    tiny = dimod.BinaryQuadraticModel({0: 1}, {}, 0, dimod.BINARY)
    openjij.SASampler().sample(tiny, num_reads=1, num_sweeps=10, seed=1)
    neal.SimulatedAnnealingSampler().sample(tiny, num_reads=1, num_sweeps=10, seed=1)
    done = {(r["id"], r["model"], r["solver"]) for r in load("sa")}
    for n in (12, 20, 32):
        for family in FAMILIES:
            for seed in range(5):
                p, meta = generate(family, n, seed)
                save_instance(p, meta)
                upper, _ = upper_bound(p)
                ref = flow_reference(p, limit=5)
                optimum = ref["optimum"]
                # Alternate ordering to avoid always giving the second model
                # the same systematic warm-cache advantage.
                names = MODELS if seed % 2 == 0 else tuple(reversed(MODELS))
                for name in names:
                    start = time.perf_counter()
                    bqm = build(p, name, upper + 1)
                    build_seconds = time.perf_counter() - start
                    for solver in ("openjij_sa", "neal_sa"):
                        if (meta["id"], name, solver) in done:
                            continue
                        result = sa_run(p, bqm, solver, optimum, meta["rng_seed"] % (2**31 - 1))
                        append("sa", dict(**meta, model=name, solver=solver, reference=ref,
                                          penalty=upper + 1, optimum=optimum,
                                          variables=bqm.num_variables, couplings=bqm.num_interactions,
                                          build_seconds=build_seconds, **result))
                print("sa", meta["id"], "optimum", optimum, flush=True)


def stage_dimod():
    import neal
    import openjij
    done = {(r["id"], r["model"]) for r in load("dimod")}
    for n in (6, 8, 12):
        for family in ("ktree2", "grid_square", "regular3", "er_sparse"):
            p, meta = generate(family, n, 0)
            optimum = exact_subset(p)
            upper, _ = upper_bound(p)
            for name in MODELS:
                if (meta["id"], name) in done:
                    continue
                bqm = build(p, name, upper + 1)
                labels = list(bqm.variables)
                indexed, audit = energy_audit(bqm)
                beta = [float(v) for v in neal.default_beta_range(indexed)]
                result = dict(**meta, model=name, optimum=optimum, audit_max_error=audit,
                              sweeps=300, beta_range=beta, samplers={})
                for solver in ("dimod_reference_sa", "openjij_sa"):
                    records = []
                    sampler = dimod.SimulatedAnnealingSampler() if solver.startswith("dimod") else openjij.SASampler()
                    for read in range(10):
                        read_seed = 1103 + 104729 * read
                        start = time.perf_counter()
                        if solver.startswith("dimod"):
                            random.seed(read_seed)
                            response = sampler.sample(indexed, num_reads=1, num_sweeps=300, beta_range=beta)
                        else:
                            response = sampler.sample(indexed, num_reads=1, num_sweeps=300,
                                                      beta_min=beta[0], beta_max=beta[1], seed=read_seed)
                        duration = time.perf_counter() - start
                        state = response.first.sample
                        energy = float(indexed.energy(state))
                        error = abs(energy - response.first.energy)
                        assert error < 1e-6
                        valid, cost = decode(p, {v: state[i] for i, v in enumerate(labels)})
                        records.append(dict(feasible=valid, cost=cost, energy=energy,
                                            energy_error=error, seconds=duration, seed=read_seed))
                    result["samplers"][solver] = records
                append("dimod", result)
                print("dimod crosscheck", meta["id"], name, flush=True)


def stage_exhaustive():
    cases = [
        SteinerTree(["0", "1", "2", "3"], [("0", "1", 1), ("1", "2", 2), ("2", "3", 1), ("3", "0", 3)], ["0", "2"]),
        SteinerTree(["0", "1", "2", "3"], [(str(u), str(v), 1 + (u + v) % 3) for u, v in combinations(range(4), 2)], ["0", "2", "3"]),
        SteinerTree(["0", "1", "2", "3", "4"], [("0", "1", 1), ("1", "2", 1), ("2", "3", 1), ("3", "4", 1), ("4", "1", 1)], ["0", "4"]),
    ]
    done = {(r["case"], r["model"]) for r in load("exhaustive")}
    for case, p in enumerate(cases):
        for name in MODELS:
            if (case, name) in done:
                continue
            upper, _ = upper_bound(p)
            penalty = upper + 1
            bqm = build(p, name, penalty)
            response = dimod.ExactSolver().sample(bqm)
            labels = list(response.variables)
            arc_indices = [i for i, v in enumerate(labels) if v[0] == "e"]
            costs = {frozenset((u, v)): w for u, v, w in p.edges}
            coeff = np.array([costs[frozenset(v[1:])] if v[0] == "e" else 0 for v in labels])
            penalty_values = (response.record.energy - response.record.sample @ coeff) / penalty
            assert penalty_values.min() >= 0
            assert np.allclose(penalty_values, np.round(penalty_values))
            minima = {}
            for state, value in zip(response.record.sample, penalty_values):
                key = tuple(int(state[i]) for i in arc_indices)
                minima[key] = min(minima.get(key, float("inf")), float(value))
            zero_count = 0
            for key, value in minima.items():
                valid, _ = decode(p, {labels[i]: bit for i, bit in zip(arc_indices, key)})
                assert (value == 0) == valid, (case, name, key, value, valid)
                zero_count += int(value == 0)
            optimum = exact_subset(p)
            assert abs(response.first.energy - optimum) < 1e-6
            append("exhaustive", dict(case=case, model=name, variables=bqm.num_variables,
                                      assignments=len(response), edge_assignments=len(minima),
                                      valid_edge_assignments=zero_count, optimum=optimum,
                                      minimum_penalty=float(penalty_values.min()),
                                      smallest_positive_penalty=float(min(penalty_values[penalty_values > 0]))))
            print("exhaustive", case, name, len(response), flush=True)


def stage_steinlib():
    from .benchmark_steinlib import read_stp, KNOWN_OPT
    done = {(r["id"], r["model"], r["solver"]) for r in load("steinlib")}
    for name, optimum in KNOWN_OPT.items():
        p = read_stp(name)
        meta = dict(id=name, family="steinlib_B", requested_n=len(p.nodes), n=len(p.nodes),
                    terminal_fraction=len(p.terminals) / len(p.nodes), seed=0)
        save_instance(p, meta)
        counts = size_counts(p)
        upper, _ = upper_bound(p)
        for model_name in MODELS:
            start = time.perf_counter()
            bqm = build(p, model_name, upper + 1)
            build_seconds = time.perf_counter() - start
            assert (bqm.num_variables, bqm.num_interactions) == (counts[model_name + "_variables"], counts[model_name + "_couplings"])
            for solver in ("openjij_sa", "neal_sa"):
                if (name, model_name, solver) in done:
                    continue
                result = sa_run(p, bqm, solver, optimum, 983 + int(name[1:]))
                append("steinlib", dict(**meta, model=model_name, solver=solver, optimum=optimum,
                                        reference_source="https://steinlib.zib.de/showset.php?B",
                                        penalty=upper + 1, variables=bqm.num_variables,
                                        couplings=bqm.num_interactions, build_seconds=build_seconds,
                                        size=counts, **result))
        print("steinlib", name, flush=True)


def sqa_worker(problem, name, penalty, seed, conn):
    try:
        import openjij
        bqm = build(problem, name, penalty)
        labels = list(bqm.variables)
        spin = bqm.relabel_variables({v: i for i, v in enumerate(labels)}, inplace=False).change_vartype(dimod.SPIN, inplace=False)
        # Explicit normalization and deliberately short, untuned pilot only.
        spin.normalize()
        records = []
        sampler = openjij.SQASampler()
        for i in range(5):
            start = time.perf_counter()
            response = sampler.sample(spin, num_reads=1, num_sweeps=100, trotter=4,
                                      beta=5, gamma=1, seed=seed + i * 104729)
            duration = time.perf_counter() - start
            energy_error = abs(float(spin.energy(response.first.sample)) - response.first.energy)
            assert energy_error < 1e-6
            sample = {v: int((response.first.sample[j] + 1) // 2) for j, v in enumerate(labels)}
            valid, cost = decode(problem, sample)
            records.append(dict(feasible=valid, cost=cost, seconds=duration,
                                original_qubo_energy=float(bqm.energy(sample)), energy_error=energy_error))
        conn.send(dict(status="completed", reads=records))
    except Exception as error:
        conn.send(dict(status="error", error=repr(error)))
    finally:
        conn.close()


def stage_sqa():
    done = {(r["id"], r["model"]) for r in load("sqa")}
    context = mp.get_context("spawn")
    for family in ("ktree2", "grid_square", "regular3", "er_sparse"):
        p, meta = generate(family, 8, 0)
        for name in MODELS:
            if (meta["id"], name) in done:
                continue
            upper, _ = upper_bound(p)
            recv, send = context.Pipe(duplex=False)
            worker = context.Process(target=sqa_worker, args=(p, name, upper + 1, meta["rng_seed"] % (2**31 - 1), send))
            start = time.perf_counter()
            worker.start()
            send.close()
            worker.join(12)
            if worker.is_alive():
                worker.terminate()
                worker.join(2)
                if worker.is_alive():
                    worker.kill()
                    worker.join()
                result = dict(status="timeout", reads=[])
            else:
                result = recv.recv() if recv.poll() else dict(status="worker_failed", reads=[])
            recv.close()
            append("sqa", dict(**meta, model=name, optimum=exact_subset(p),
                               timeout_seconds=12, elapsed=time.perf_counter() - start,
                               sweeps=100, trotter=4, beta=5, gamma=1, **result))
            print("sqa", meta["id"], name, result["status"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["correctness", "correctness_unlimited", "exhaustive", "size", "sa", "dimod", "sqa", "steinlib", "environment"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "environment":
        packages = {p: importlib.metadata.version(p) for p in ("dimod", "dwave-neal", "openjij", "gurobipy", "networkx", "numpy", "matplotlib")}
        record = dict(python=platform.python_version(), platform=platform.platform(), packages=packages,
                      parent_encoding="Fowler n*C(q,2)+(1-q)*s", penalty="pruned MST upper bound + 1",
                      schedule="SA: geometric beta with Neal automatic endpoints, shared with OpenJij; dimod reference: linear beta",
                      output=str(OUT), root_rule="Synthetic: smallest selected terminal; SteinLib: first terminal listed in STP file", completion="deterministic min-fill",
                      main_budget="Separate phases: 10 fixed-work reads; then 0.3 sampler seconds, max 5000 reads; 1000 sweeps/read",
                      note="Time budget excludes decoding and energy audits; complete reads may overshoot. Phases use disjoint seeds.")
        (OUT / "environment.json").write_text(json.dumps(record, indent=2))
        print(json.dumps(record, indent=2))
    else:
        globals()["stage_" + args.stage]()


if __name__ == "__main__":
    main()
