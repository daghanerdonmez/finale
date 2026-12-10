"""Fixed-setting study, with batch-level metrics and saved instances.

Run with PYTHONDONTWRITEBYTECODE=1 venv/bin/python -m
SteinerTreeProblemQUBO.research.run_clear_comparison --stage STAGE.
The previous study is retained unchanged. No calibration or penalty tuning.
"""
import argparse
from collections import deque
import hashlib
import importlib.metadata
import json
import multiprocessing as mp
from pathlib import Path
import platform
import random
import time
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import dimod
import networkx as nx
import numpy as np

from .benchmark_graph_families import (SteinerTree, build, decode, exact_subset,
    flow_reference, generate, graph_of, size_counts, upper_bound)

OUT = Path("output/chordal_fixed_sa_canonical_2026-10-17")
FAMILIES = ("ktree2", "ktree4", "grid_narrow", "grid_strip4", "grid_square",
            "regular3", "regular4", "er_sparse", "er_dense")
MODELS = ("fowler", "chordal")
READS, SWEEPS, REPEATS = 100, 5000, 3
DONE = {}
TIMING_MODE = "serial"


def seed_for(value):
    return int(hashlib.sha256(value.encode()).hexdigest()[:8], 16) % (2**31 - 1)


def read_rows(stage):
    path = OUT / (stage + ".jsonl")
    return [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []


def append(stage, record):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / (stage + ".jsonl")).open("a") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")


def make_case(family, n, seed, fraction=.3, placement="uniform", costs="random", terminals="fraction"):
    # Topology and weights do not depend on terminal count or placement.
    if family == "grid_strip4":
        g = nx.convert_node_labels_to_integers(nx.grid_2d_graph(4, max(2, round(n / 4))))
        nodes = [str(v) for v in range(len(g))]
        pairs = [(str(u), str(v)) for u, v in sorted(g.edges)]
    else:
        original, _ = generate(family, n, seed + 100, fraction=.3)
        nodes = original.nodes
        pairs = [(u, v) for u, v, _ in original.edges]
    rng = random.Random(seed_for(f"weights:{family}:{n}:{seed}"))
    edges = [(u, v, rng.randint(1, 10)) for u, v in pairs]
    if costs == "unit":
        edges = [(u, v, 1) for u, v in pairs]
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(pairs)
    root = "0"
    ordering = [v for v in nodes if v != root]
    rng = random.Random(seed_for(f"terminals:{family}:{n}:{seed}"))
    rng.shuffle(ordering)
    if placement == "clustered":
        ranking = {v: i for i, v in enumerate([root] + ordering)}
        ordering = list(nx.bfs_tree(graph, root, sort_neighbors=lambda a: sorted(a, key=ranking.get)))[1:]
    k = min(len(nodes) - 1, max(3, round(fraction * len(nodes))))
    if terminals == "two":
        k = 2
    elif terminals == "all":
        k = len(nodes)
    chosen = [root] + ordering[:k - 1]
    problem = SteinerTree(nodes, edges, chosen)
    case_id = f"{family}_n{n}_s{seed}_t{fraction}_{placement}_{costs}_{terminals}"
    meta = dict(id=case_id, family=family, requested_n=n, n=len(nodes), seed=seed,
                terminal_fraction_requested=fraction, terminal_fraction=len(chosen)/len(nodes),
                terminal_count=len(chosen), placement=placement, costs=costs, terminal_mode=terminals,
                root=root, edges=len(edges))
    return problem, meta


def save_case(problem, meta):
    folder = OUT / "instances"
    folder.mkdir(parents=True, exist_ok=True)
    payload = dict(**meta, nodes=problem.nodes, weighted_edges=problem.edges, terminals=problem.terminals)
    path = folder / (meta["id"] + ".json")
    text = json.dumps(payload, sort_keys=True, indent=1)
    if path.exists():
        assert path.read_text() == text, "Attempt to change an existing instance"
    else:
        path.write_text(text)


def optimum_dp(problem):
    """Exact subset-of-terminals DP, independent of both QUBO formulations.

    D[S,v] joins terminals S and vertex v. Merge two proper terminal
    subsets at v, then take the shortest-path closure. Root is kept as
    the final evaluation vertex, reducing the subset dimension by one.
    """
    graph = graph_of(problem)
    if len(problem.terminals) == 2:
        return int(nx.shortest_path_length(graph, *problem.terminals, weight="weight"))
    if len(problem.terminals) == len(problem.nodes):
        return int(nx.minimum_spanning_tree(graph).size(weight="weight"))
    if nx.is_tree(graph):
        return upper_bound(problem)[0]
    nodes = list(problem.nodes)
    index = {v: i for i, v in enumerate(nodes)}
    distances = np.asarray(nx.floyd_warshall_numpy(graph, nodelist=nodes), dtype=np.int64)
    targets = [index[v] for v in problem.terminals[1:]]
    table = np.full((1 << len(targets), len(nodes)), 10**12, dtype=np.int64)
    for mask in range(1, len(table)):
        if mask & (mask - 1) == 0:
            table[mask] = distances[targets[mask.bit_length() - 1]]
            continue
        merged = np.full(len(nodes), 10**12, dtype=np.int64)
        anchor = mask & -mask
        part = (mask - 1) & mask
        while part:
            other = mask ^ part
            if part & anchor and other:
                np.minimum(merged, table[part] + table[other], out=merged)
            part = (part - 1) & mask
        table[mask] = np.min(merged[:, None] + distances, axis=0)
    return int(table[-1, index[problem.terminals[0]]])


def get_reference(problem, meta, published=None):
    path = OUT / "references" / (meta["id"] + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return json.loads(path.read_text())
    started = time.perf_counter()
    optimum = int(published) if published is not None else optimum_dp(problem)
    result = dict(optimum=optimum, certified=True,
                  method="SteinLib published optimum" if published is not None else "exact terminal-subset dynamic programming",
                  seconds=time.perf_counter()-started)
    path.write_text(json.dumps(result, indent=2))
    return result


def prepare(bqm):
    import neal
    import openjij
    # The updater scans indices sequentially. Both formulations must use the
    # same semantic order, rather than their builders' different insertion order.
    labels = sorted(bqm.variables, key=repr)
    relabeled = bqm.relabel_variables(dict(zip(labels, range(len(labels)))), inplace=False)
    linear = {i: float(relabeled.linear[i]) for i in range(len(labels))}
    quadratic = {(min(u,v),max(u,v)):float(b) for (u,v),b in relabeled.quadratic.items()}
    quadratic = dict(sorted(quadratic.items()))
    indexed = dimod.BinaryQuadraticModel({}, {}, float(bqm.offset), dimod.BINARY)
    indexed.add_variables_from(linear)
    indexed.add_interactions_from(quadratic)
    q, offset = indexed.to_qubo()
    oj_model = openjij.BinaryQuadraticModel(linear,quadratic,offset,dimod.BINARY,sparse=True)
    assert list(indexed.variables) == list(range(len(labels)))
    assert list(oj_model.variables) == list(range(len(labels)))
    beta = [float(v) for v in neal.default_beta_range(indexed)]
    assert 0 < beta[0] < beta[1] < 1e8
    rng = random.Random(1739)
    for _ in range(10):
        bits = {i: rng.randrange(2) for i in range(len(labels))}
        energy = indexed.energy(bits)
        assert abs(energy - oj_model.energy(bits)) < 1e-6
        assert abs(energy - (offset + sum(b*bits[u]*bits[v] for (u,v),b in q.items()))) < 1e-6
    return labels, indexed, oj_model, beta


def sample_batch(problem, bqm, prepared, meta, model, repeat, solver="openjij_sa", seconds=None):
    import neal
    import openjij
    labels, indexed, oj_model, beta = prepared
    sampler = openjij.SASampler() if solver == "openjij_sa" else neal.SimulatedAnnealingSampler()
    base = seed_for(f"{meta['id']}:{solver}:{repeat}:{'time' if seconds else 'work'}")
    states, energies, durations, completions, seeds = [], [], [], [], []
    start = time.perf_counter()
    while (len(states) < READS if seconds is None else time.perf_counter()-start < seconds):
        seed = (base + 104729*len(states)) % (2**31-1)
        t = time.perf_counter()
        if solver == "openjij_sa":
            result = sampler.sample(oj_model, num_reads=1, num_sweeps=SWEEPS,
                                    beta_min=beta[0], beta_max=beta[1], seed=seed)
        else:
            result = sampler.sample(indexed, num_reads=1, num_sweeps=SWEEPS,
                                    beta_range=beta, seed=seed)
        durations.append(time.perf_counter()-t)
        first = result.first
        states.append([int(first.sample[i]) for i in range(len(labels))])
        energies.append(float(first.energy))
        completions.append(time.perf_counter()-start)
        seeds.append(seed)
    elapsed = time.perf_counter()-start
    matrix = np.asarray(states, dtype=np.int8)
    true_energies = indexed.energies((matrix, list(range(len(labels)))))
    assert np.max(np.abs(true_energies - energies), initial=0) < 1e-6
    records = []
    for i, state in enumerate(states):
        valid, cost = decode(problem, dict(zip(labels,state)))
        penalty = true_energies[i] - cost
        assert penalty >= -1e-6
        if abs(penalty)<1e-6:
            assert valid
        records.append(dict(seed=seeds[i], feasible=valid, cost=cost, energy=float(true_energies[i]),
                            seconds=durations[i], completed_at=completions[i],
                            within_budget=seconds is None or completions[i]<=seconds))
    return dict(solver=solver, repeat=repeat, sweeps=SWEEPS, requested_reads=READS if seconds is None else None,
                time_budget=seconds, sampler_seconds=sum(durations), batch_seconds=elapsed,
                beta_range=beta, reads=records, max_energy_error=float(np.max(np.abs(true_energies-energies),initial=0)))


def run_case(stage, problem, meta, repeats=1, solver="openjij_sa", time_budget=None, published=None):
    save_case(problem,meta)
    reference = get_reference(problem,meta,published)
    counts = size_counts(problem)
    upper,_ = upper_bound(problem)
    penalty = upper+1
    if stage not in DONE:
        DONE[stage] = {(r['id'],r['model'],r['repeat'],r['solver']) for r in read_rows(stage)}
    done = DONE[stage]
    names = MODELS if meta['seed']%2==0 else tuple(reversed(MODELS))
    for model in names:
        if all((meta['id'],model,r,solver) in done for r in range(repeats)):
            continue
        t = time.perf_counter()
        bqm = build(problem,model,penalty)
        build_seconds=time.perf_counter()-t
        assert (bqm.num_variables,bqm.num_interactions)==(counts[model+'_variables'],counts[model+'_couplings'])
        t=time.perf_counter()
        prepared=prepare(bqm)
        prepare_seconds=time.perf_counter()-t
        for repeat in range(repeats):
            if (meta['id'],model,repeat,solver) in done:
                continue
            result=sample_batch(problem,bqm,prepared,meta,model,repeat,solver,time_budget)
            optimum=reference['optimum']
            eligible=[r for r in result['reads'] if r['within_budget']]
            valid=[r for r in eligible if r['feasible']]
            assert all(r['cost']>=optimum for r in valid)
            best=min((r['cost'] for r in valid),default=None)
            best_index=min((i for i,r in enumerate(result['reads']) if r['within_budget'] and r['feasible']),
                           key=lambda i:result['reads'][i]['cost'],default=None)
            if best_index is not None:
                # Seeds preserve every read; the best solution is also rerunnable.
                result['best_read_seed']=result['reads'][best_index]['seed']
            row=dict(**meta,model=model,optimum=optimum,reference=reference,penalty=penalty,
                     timing_mode=TIMING_MODE,
                     variable_order='common canonical semantic order',
                     counts=counts,variables=bqm.num_variables,couplings=bqm.num_interactions,
                     build_seconds=build_seconds,prepare_seconds=prepare_seconds,
                     feasible_reads=len(valid),eligible_reads=len(eligible),
                     optimal_reads=sum(r['cost']==optimum for r in valid),
                     optimum_found=any(r['cost']==optimum for r in valid),
                     best_feasible_cost=best,best_gap_percent=(100*(best/optimum-1) if best is not None else None),
                     **result)
            append(stage,row)
            done.add((meta['id'],model,repeat,solver))
            print(stage,meta['id'],model,repeat,'best',best,'opt',optimum,
                  'seconds',round(result['batch_seconds'],2),flush=True)


def stage_validate():
    # Crosscheck the new reference algorithm against all 120 independently
    # Gurobi-certified references from the original experiment.
    old=Path('output/chordal_experiments_2026-10-17')
    refs={r['id']:r for r in [json.loads(s) for s in (old/'sa.jsonl').read_text().splitlines()]}
    for case_id,row in refs.items():
        data=json.loads((old/'instances'/(case_id+'.json')).read_text())
        p=SteinerTree(data['nodes'],[tuple(e) for e in data['edges']],data['terminals'])
        assert row['reference']['status']==2
        assert optimum_dp(p)==row['optimum'],case_id
    checks=[]
    for family in FAMILIES:
        p,meta=make_case(family,8,0)
        dp=optimum_dp(p)
        assert dp==exact_subset(p)
        checks.append(dict(id=meta['id'],optimum=dp,method='exhaustive optional-vertex subsets'))
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'reference_validation.json').write_text(json.dumps(dict(previous_gurobi_matches=len(refs),
                                                               exhaustive_checks=checks),indent=2))
    print('Validated reference DP against 120 Gurobi references and 9 exhaustive cases.',flush=True)


def stage_main():
    cases=[]
    for n in (12,20,32):
        for family in FAMILIES:
            for seed in range(5):
                p,meta=make_case(family,n,seed)
                cases.append((p,meta,None))
    parallel_cases('main',cases,repeats=REPEATS)


def stage_variants():
    cases=[]
    for family in ('grid_square','regular4','er_dense'):
        for seed in range(3):
            for fraction in (.1,.3,.6):
                for placement in ('uniform','clustered'):
                    for costs in ('random','unit'):
                        p,meta=make_case(family,20,seed,fraction,placement,costs)
                        cases.append((p,meta,None))
    parallel_cases('variants',cases)


def stage_controls():
    cases=[]
    for family in ('tree','complete'):
        for n in (12,20):
            for seed in range(3):
                p,meta=make_case(family,n,seed)
                cases.append((p,meta,None))
    for family in ('grid_square','regular4'):
        for n in (12,20):
            for seed in range(3):
                for mode in ('two','all'):
                    p,meta=make_case(family,n,seed,terminals=mode)
                    cases.append((p,meta,None))
    parallel_cases('controls',cases)


def parallel_worker(job):
    stage,problem,meta,published,repeats,solver,done=job
    global TIMING_MODE,append
    TIMING_MODE='parallel_quality'
    DONE[stage]=done
    output=[]
    def collect(_,row):output.append(row)
    append=collect
    run_case(stage,problem,meta,repeats=repeats,solver=solver,published=published)
    return output


def parallel_cases(stage,cases,repeats=1,solver='openjij_sa'):
    done={(r['id'],r['model'],r['repeat'],r['solver']) for r in read_rows(stage)}
    jobs=[(stage,p,meta,published,repeats,solver,done) for p,meta,published in cases
          if any((meta['id'],model,r,solver) not in done for model in MODELS for r in range(repeats))]
    with mp.get_context('spawn').Pool(3) as pool:
        for rows in pool.imap_unordered(parallel_worker,jobs):
            for row in rows:append(stage,row)


def stage_runtime():
    # Dedicated serial timing, independent of contended quality-run durations.
    for family in FAMILIES:
        for seed in range(3):
            p,meta=make_case(family,32,seed)
            run_case('runtime',p,meta)


def stage_time():
    for family in FAMILIES:
        for seed in range(5):
            p,meta=make_case(family,20,seed)
            run_case('time',p,meta,time_budget=2.0)


def stage_neal():
    cases=[]
    for family in FAMILIES:
        for seed in range(2):
            p,meta=make_case(family,12,seed)
            cases.append((p,meta,None))
    parallel_cases('neal',cases,solver='neal_sa')


def stage_size():
    done={r['id'] for r in read_rows('size')}
    for n in (20,40,80,160):
        for family in FAMILIES+('tree','complete'):
            for seed in range(1 if family=='complete' else 5):
                p,meta=make_case(family,n,seed)
                if meta['id'] in done:
                    continue
                save_case(p,meta)
                counts=size_counts(p)
                # meta already contains original edge count.
                counts.pop('edges');counts.pop('root')
                append('size',dict(**meta,**counts))
            print('size',family,n,flush=True)


def stage_steinlib():
    from .benchmark_steinlib import read_stp,KNOWN_OPT
    cases=[]
    for i in range(1,7):
        name=f'b{i:02}'
        raw=read_stp(name)
        p=SteinerTree(raw.nodes,raw.edges,raw.terminals)
        meta=dict(id=name,family='steinlib_B',requested_n=len(p.nodes),n=len(p.nodes),seed=i,
                  terminal_fraction_requested=None,terminal_fraction=len(p.terminals)/len(p.nodes),
                  terminal_count=len(p.terminals),placement='published',costs='published',
                  terminal_mode='published',root=p.terminals[0],edges=len(p.edges))
        cases.append((p,meta,KNOWN_OPT[name]))
    parallel_cases('steinlib',cases)


def stage_environment():
    OUT.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),Path(__file__).with_name('steiner_to_bqm_chordal.py'),
           Path(__file__).with_name('benchmark_graph_families.py'),
           Path('SteinerTreeProblemQUBO/AlexFowler/steiner_to_bqm_alex.py')]
    metadata=dict(date='2026-10-17',reads=READS,sweeps=SWEEPS,main_repeats=REPEATS,
                  main_sizes=[12,20,32],main_graph_seeds=5,families=list(FAMILIES),
                  quality_workers=3,runtime_measurements='separate serial 100-read batches at n~32, three instances per family',
                  variants=dict(n=20,families=['grid_square','regular4','er_dense'],graph_seeds=3,
                                terminal_fractions=[.1,.3,.6],placements=['uniform','clustered'],costs=['random','unit']),
                  controls=dict(families=['tree','complete'],sizes=[12,20],graph_seeds=3,
                                terminal_special_cases=['two terminals: shortest path','all terminals: minimum spanning tree']),
                  steinlib=['b01','b02','b03','b04','b05','b06'],
                  beta='Neal automatic endpoints; OpenJij geometric schedule',
                  solver='OpenJij SA; distinct seed per individual read; public OpenJij BQM reused within each model',
                  variable_order='Common canonical order: semantic variable names sorted by repr, edges before ordering variables; canonical integer indices and quadratic-pair order',
                  parent_penalty='Fowler original, identical in both models',penalty_weight='pruned-MST feasible cost + 1',
                  root='0 for synthetic cases; first published terminal for SteinLib',
                  main_terminals='30%, at least 3 and at most n-1',main_costs='integers uniform 1..10',
                  time_comparison='2-second sampling deadline at n~20; results returning after deadline excluded',
                  python=platform.python_version(),platform=platform.platform(),logical_cores=os.cpu_count(),
                  packages={p:importlib.metadata.version(p) for p in ('dimod','dwave-neal','openjij','networkx','numpy','gurobipy')},
                  source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (OUT/'protocol.json').write_text(json.dumps(metadata,indent=2))
    print(json.dumps(metadata,indent=2))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['environment','validate','main','variants','controls','time','runtime','neal','size','steinlib'],required=True)
    args=parser.parse_args()
    globals()['stage_'+args.stage]()


if __name__=='__main__':
    main()
