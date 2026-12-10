"""51 solver instances, six QUBOs, three repeats; preserve matching saved runs."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone, timedelta
import fcntl
import gc
from getpass import getpass
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import sys
import time
from urllib.parse import urlsplit

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = HERE.parent / "chordal_fresh_2026-11-10"
OPT = HERE.parent / "verified_optima_2026-12-10"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OLD))
import run as legacy
import numpy as np
import networkx as nx
import dimod
import neal
import openjij
from tqdm import tqdm
from SteinerTreeProblemQUBO.research.steiner_to_bqm_chitty import steiner_to_bqm_chitty
import lucas

MODELS = ("CO", "COL", "CH", "CHL", "Chitty", "Lucas")
REPEATS = 3
BUDGET = {"reads": 100, "sweeps": 1000, "seconds": 2.0, "main_repeats": REPEATS}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def cases(all_instances=False):
    panels = read(OLD / "panels.json")
    ids = panels["structure"] + [i for i in panels["main"] if not i.startswith("study_")]
    assert len(ids) == len(set(ids)) == 106
    result = {}
    for case_id in ids:
        path = OLD / "instances" / f"{case_id}.json"
        case = read(path)
        reference = read(OPT / "instances" / f"{case_id}.json")
        assert reference["verified"] and reference["source_sha256"] == sha(path)
        result[case_id] = (case, reference)
    if all_instances:
        return result
    selected = {key: value for key, value in result.items()
                if (value[0]["family"] in ("grid_narrow", "regular3", "er60")
                    and value[0]["n"] in (12,20,32)) or value[0]["panel"] == "benchmark"}
    assert len(selected) == 51
    return selected


def result_path(solver, case_id, model, budget, repeat):
    return HERE / solver / "runs" / f"{case_id}__{model}__{budget}__r{repeat}.json"


def plan(solver, data):
    budgets = ("work", "time") if solver == "openjij" else ("1s", "5s")
    groups = [(case_id, model) for case_id in data for model in MODELS]
    random.Random(legacy.seed_for("extension-model-order", solver)).shuffle(groups)
    return [(case_id, model, budget, repeat) for case_id, model in groups
            for budget in budgets for repeat in range(REPEATS)]


def metadata(case_id, case, reference, model, budget, repeat):
    return dict(instance=case_id, family=case["family"], n=case["n"], model=model,
                budget=budget, repeat=repeat, optimum=reference["optimum"],
                instance_sha256=reference["source_sha256"])


def summarize(solver, data):
    import csv
    rows = []
    for job in plan(solver, data):
        path = result_path(solver, *job)
        if not path.exists():
            continue
        r = read(path)
        rows.append({k: r.get(k) for k in ("instance", "family", "n", "model", "budget", "repeat",
                    "optimum", "best_cost", "gap_percent", "found_feasible", "found_optimum",
                    "sampling_seconds", "solver_seconds", "elapsed_seconds", "eligible_reads",
                    "reused", "source_file")})
    directory = HERE / solver
    directory.mkdir(exist_ok=True)
    if rows:
        tmp = directory / "summary.csv.tmp"
        with tmp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(directory / "summary.csv")
    total = len(plan(solver, data))
    report = dict(total=total, completed=len(rows), reused=sum(bool(r["reused"]) for r in rows),
                  pending=total-len(rows), fraction=len(rows)/total)
    save(directory / "status.json", report)
    size_rows = []
    for path in sorted((HERE / "sizes").glob("*.json")):
        r = read(path)
        size_rows.append(dict(instance=r.get("instance", r.get("id")), model=r["model"],
                              family=r["family"], n=int(r["n"]), variables=int(r["variables"]),
                              couplings=int(r["couplings"])))
    if size_rows:
        # Each solver has its own temporary path if two terminals run together.
        tmp = HERE / f"model_sizes.{os.getpid()}.tmp"
        with tmp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(size_rows[0]))
            writer.writeheader()
            writer.writerows(size_rows)
        tmp.replace(HERE / "model_sizes.csv")
    return report


def import_legacy(data):
    """Strict metadata checks, immutable source hashes and pointers, no resampling."""
    assert read(OLD / "locked_budget.json")["budget"] == BUDGET
    old_protocol = read(OLD / "protocol.json")
    for relative, expected in old_protocol["sha256"].items():
        assert sha(ROOT / relative) == expected, f"Legacy source changed: {relative}"
    for package, expected in old_protocol["packages"].items():
        assert importlib.metadata.version(package) == expected, package
    counts = Counter()
    previous_cases = read(OLD / "panels.json")["main"]
    for case_id in previous_cases:
        case, ref = data[case_id]
        source = OLD / "main" / f"{case_id}.json"
        old = read(source)
        assert old["budget"] == BUDGET and old["reference"]["optimum"] == ref["optimum"]
        assert old["id"] == case_id and old["n"] == case["n"]
        source_hash = sha(source)
        for batch in old["batches"]:
            model, budget, repeat = batch["model"], batch["mode"], batch["repeat"]
            assert model in MODELS[:4] and repeat in range(3)
            assert batch["beta_min"] > 0 and batch["beta_max"] > batch["beta_min"]
            cost = batch["best_cost"]
            assert cost is None or cost >= ref["optimum"]
            target = result_path("openjij", case_id, model, budget, repeat)
            if not target.exists():
                row = {k: v for k, v in batch.items() if k != "reads"}
                row.update(metadata(case_id, case, ref, model, budget, repeat), reused=True,
                           source_file=str(source.relative_to(ROOT)), source_sha256=source_hash,
                           raw_data_pointer={"batch_model": model, "mode": budget, "repeat": repeat})
                save(target, row)
            counts["openjij_ordering"] += 1
        for source in (OLD / "toshiba/jobs").glob(f"{case_id}_*.json"):
            row = read(source)
            model, repeat = row["model"], row["repeat"]-1
            seconds = row["requested_seconds"]
            assert row["instance"] == case_id and model in MODELS[:4]
            assert repeat in range(3) and seconds in (1, 5) and row["sdk"] == "1.7.3"
            assert row["optimum"] == ref["optimum"]
            assert row["penalty"] == old["reference"]["penalty"] and len(row["returned"]) <= 10
            cost = row["best_valid_cost"]
            target = result_path("toshiba", case_id, model, f"{seconds}s", repeat)
            if not target.exists():
                out = dict(row)
                out.update(metadata(case_id, case, ref, model, f"{seconds}s", repeat),
                           best_cost=cost, found_feasible=cost is not None, reused=True,
                           source_file=str(source.relative_to(ROOT)), source_sha256=sha(source))
                save(target, out)
            counts["toshiba_ordering"] += 1
        source = OLD / "chitty_matched_original/cases" / f"{case_id}.json"
        chitty = read(source)
        weights = {(r["balance_weight"], r["capacity_weight"]) for r in chitty}
        assert len(weights) == 1
        weight = list(next(iter(weights)))
        weight_path = HERE / "weights" / f"{case_id}.json"
        if not weight_path.exists():
            save(weight_path, dict(weights=weight, source_file=str(source.relative_to(ROOT)),
                                  source_sha256=sha(source), policy="legacy calibrated Chitty weights"))
        assert read(weight_path)["weights"] == weight
        for row in chitty:
            repeat = row["repeat"]
            assert row["id"] == case_id and row["model"] == "Chitty" and repeat in range(3)
            assert row["budget_seconds"] == 2 and row["sweeps"] == 1000
            assert row["optimum"] == ref["optimum"]
            assert row["base_seed"] == legacy.seed_for("sampler", "main", case_id, "time", repeat)
            target = result_path("openjij", case_id, "Chitty", "time", repeat)
            if not target.exists():
                out = dict(row)
                out.update(metadata(case_id, case, ref, "Chitty", "time", repeat),
                           best_cost=row["best_direct_cost"], found_feasible=bool(row["direct_tree"]),
                           found_optimum=bool(row["optimal"]), eligible_reads=row["completed_reads"],
                           reused=True, source_file=str(source.relative_to(ROOT)), source_sha256=sha(source))
                save(target, out)
            counts["openjij_chitty"] += 1
    assert counts == {"openjij_ordering": 864, "toshiba_ordering": 864, "openjij_chitty": 108}, counts
    save(HERE / "reuse_audit.json", dict(counts))


def weights(case, problem):
    """Same calibration rule as the legacy Chitty study, once per instance."""
    path = HERE / "weights" / f"{case['id']}.json"
    path.parent.mkdir(exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            from compare_chitty import calibrate
            weight = legacy.upper_bound(problem)[0] + 1
            selected, _, _, trials = calibrate(problem, case["id"], True, (weight, weight))
            save(path, dict(weights=selected, policy="legacy calibration rule, independent seeds",
                            calibration=trials))
        return read(path)["weights"]


def build(case, model):
    problem = legacy.problem_of(case)
    penalty = legacy.upper_bound(problem)[0]+1
    if model in MODELS[:4]:
        bqm = legacy.build(problem, model, penalty)
        coefficients = {"penalty": penalty}
    elif model == "Chitty":
        a, b = weights(case, problem)
        bqm = steiner_to_bqm_chitty(problem, a, b)
        coefficients = {"balance_weight": a, "capacity_weight": b}
    else:
        bqm = lucas.build(problem, penalty)
        coefficients = {"penalty": penalty, "root": "free", "max_depth": case["n"]//2}
    bqm.remove_interactions_from([pair for pair, value in bqm.quadratic.items() if value == 0])
    return problem, bqm, coefficients


def decode(problem, model, sample):
    if model in MODELS[:4]:
        return legacy.decode(problem, sample)
    selected = []
    for u, v, cost in problem.edges:
        key = ("x", u, v) if model == "Chitty" else ("edge", u, v)
        if sample.get(key, 0):
            selected.append((u, v, cost))
    graph = nx.Graph()
    graph.add_nodes_from(problem.terminals)
    graph.add_weighted_edges_from(selected)
    return nx.is_tree(graph), sum(c for _, _, c in selected)


def objective(problem, model, sample):
    if model == "Lucas":
        return int(sum(cost*int(sample.get(("arc", a, b, i), 0)) for u, v, cost in problem.edges
                   for a, b in ((u, v), (v, u)) for i in range(1, len(problem.nodes)//2+1)))
    if model == "Chitty":
        return int(sum(cost*int(sample.get(("x", u, v), 0)) for u, v, cost in problem.edges))
    return int(sum(cost*int(sample.get(("e", a, b), 0)) for u, v, cost in problem.edges for a, b in ((u, v), (v, u))))


def prepare_openjij(bqm):
    """Semantic ordering as before; omit redundant full-QUBO copies for large models."""
    labels = sorted(bqm.variables, key=repr)
    indexed = bqm.relabel_variables(dict(zip(labels, range(len(labels)))), inplace=False)
    beta = [float(x) for x in neal.default_beta_range(indexed)]
    quadratic = dict(sorted(((min(u,v),max(u,v)),float(b)) for (u,v),b in indexed.quadratic.items()))
    oj = openjij.BinaryQuadraticModel(dict(indexed.linear), quadratic,
                                    float(indexed.offset), dimod.BINARY, sparse=True)
    assert list(oj.variables) == list(range(len(labels)))
    return labels, indexed, oj, beta


def sample_openjij(problem, model, bqm, prepared, case_id, budget, repeat, optimum, live):
    labels, indexed, oj, beta = prepared
    sampler = openjij.SASampler()
    base = legacy.seed_for("sampler", "main", case_id, budget, repeat)
    raw = []
    start = time.perf_counter()
    heartbeat = start
    while len(raw) < 100 if budget == "work" else time.perf_counter()-start < 2:
        seed = (base + 104729*len(raw)) % (2**31-1)
        answer = sampler.sample(oj, num_reads=1, num_sweeps=1000,
                                beta_min=beta[0], beta_max=beta[1], seed=seed).first
        completed = time.perf_counter()-start
        raw.append((seed, completed, answer))
        if time.perf_counter()-heartbeat > 5:
            live(f"{case_id} {model} {budget} r{repeat+1} read={len(raw)}")
            heartbeat = time.perf_counter()
    elapsed = time.perf_counter()-start
    records = []
    for seed, completed, answer in raw:
        bits = np.fromiter((answer.sample[i] for i in range(len(labels))), np.uint8)
        sample = dict(zip(labels, bits))
        energy = float(indexed.energy(bits))
        assert abs(answer.energy-energy) < 1e-5
        valid, cost = decode(problem, model, sample)
        obj = objective(problem, model, sample)
        assert energy >= obj-1e-5
        assert not valid or cost >= optimum
        records.append(dict(seed=seed, completed_seconds=completed, valid=bool(valid), cost=cost,
                            energy=energy, objective=obj, zero_penalty=abs(energy-obj)<1e-5,
                            eligible=budget == "work" or completed <= 2,
                            bits=np.packbits(bits, bitorder="big").tobytes().hex()))
    eligible = [r for r in records if r["eligible"]]
    costs = [r["cost"] for r in eligible if r["valid"]]
    best = min(costs, default=None)
    return dict(sampling_seconds=elapsed, eligible_reads=len(eligible), feasible_reads=len(costs),
                optimal_reads=costs.count(optimum), best_cost=best, found_feasible=best is not None,
                found_optimum=best == optimum, gap_percent=100*(best-optimum)/optimum if best is not None else None,
                beta_min=beta[0], beta_max=beta[1], reads=records)


def sample_toshiba(client, problem, model, bqm, exported, seconds, optimum):
    import amplify
    labels, variables, polynomial = exported
    client.parameters.timeout = timedelta(seconds=seconds)
    client.parameters.maxout = 10
    start = time.perf_counter()
    result = amplify.solve(polynomial, client, filter_solution=False)
    elapsed = time.perf_counter()-start
    returned = []
    for solution in result:
        bits = [int(x) for x in variables.evaluate(solution.values)]
        assert all(x in (0, 1) for x in variables.evaluate(solution.values))
        sample = dict(zip(labels, bits))
        energy = float(bqm.energy(sample))
        assert abs(energy-float(solution.objective)) < 1e-5
        valid, cost = decode(problem, model, sample)
        obj = objective(problem, model, sample)
        assert energy >= obj-1e-5 and (not valid or cost >= optimum)
        returned.append(dict(bits=np.packbits(bits, bitorder="big").tobytes().hex(), valid=bool(valid),
                             cost=cost, energy=energy, objective=obj, zero_penalty=abs(energy-obj)<1e-5))
    best = min((r["cost"] for r in returned if r["valid"]), default=None)
    return dict(returned=returned, best_cost=best, found_feasible=best is not None, found_optimum=best == optimum,
                no_candidates=not returned,
                gap_percent=100*(best-optimum)/optimum if best is not None else None,
                elapsed_seconds=elapsed, solver_seconds=result.execution_time.total_seconds(),
                job_id=result.client_result.id, status=result.client_result.message,
                requested_seconds=seconds, sdk=amplify.__version__)


def protocol():
    source_files = [Path(__file__).resolve(), HERE / "lucas.py", OLD / "run.py", OLD / "toshiba.py",
                    OLD / "compare_chitty.py", ROOT / "SteinerTreeProblemQUBO/research/steiner_to_bqm_chordal.py",
                    ROOT / "SteinerTreeProblemQUBO/research/steiner_to_bqm_chitty.py"]
    return dict(models=MODELS, repeats=3, openjij=BUDGET, toshiba_seconds=[1, 5], toshiba_maxout=10,
                source_hashes={str(p.relative_to(ROOT)): sha(p) for p in source_files},
                packages={p: importlib.metadata.version(p) for p in
                          ("openjij", "dimod", "dwave-neal", "dwave-samplers", "numpy", "amplify")})


def prepare():
    data = cases()
    current = protocol()
    path = HERE / "protocol.json"
    if path.exists() and read(path) != json.loads(json.dumps(current)):
        raise RuntimeError("Source/package configuration changed since prepare; inspect protocol.json")
    save(path, current)
    import_legacy(data)
    # Preserve old size rows, excluding terminal-set pilots.
    import csv
    with (OLD / "size.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        save(HERE / "sizes" / f"{row['id']}__{row['model']}.json", {**row, "reused": True})
    reports = {s: summarize(s, data) for s in ("openjij", "toshiba")}
    save(HERE / "plan.json", dict(instances=list(data), models=MODELS, repeats=3, solvers=reports))
    print(json.dumps(reports, indent=2))


def execute(solver, limit=None, selected_cases=None, selected_models=None):
    data = cases()
    saved_protocol = read(HERE / "protocol.json")
    current_protocol = json.loads(json.dumps(protocol()))
    if saved_protocol != current_protocol:
        migrations = HERE / "protocol_migrations.json"
        allowed = read(migrations) if migrations.exists() else []
        candidate = json.loads(json.dumps(saved_protocol))
        key = str(Path(__file__).resolve().relative_to(ROOT))
        old_hash = candidate["source_hashes"].get(key)
        new_hash = current_protocol["source_hashes"].get(key)
        if any(m["from"] == old_hash and m["to"] == new_hash for m in allowed):
            candidate["source_hashes"][key] = new_hash
        if candidate != current_protocol:
            raise RuntimeError("Protocol mismatch; no jobs submitted")
        save(HERE / "protocol_before_empty_result_fix.json", saved_protocol)
        save(HERE / "protocol.json", current_protocol)
        print("Applied compatible runner update; saved runs preserved.", flush=True)
    lock_path = HERE / solver / ".lock"
    lock_path.parent.mkdir(exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = plan(solver, data)
        if selected_cases:
            jobs = [j for j in jobs if j[0] in selected_cases]
        if selected_models:
            jobs = [j for j in jobs if j[1] in selected_models]
        saved_jobs = set()
        for job in jobs:
            path = result_path(solver, *job)
            if not path.exists():
                continue
            row = read(path)
            case_id, model, budget, repeat = job
            reference = data[case_id][1]
            expected = dict(instance=case_id, model=model, budget=budget, repeat=repeat,
                            optimum=reference["optimum"], instance_sha256=reference["source_sha256"])
            if any(row.get(key) != value for key,value in expected.items()):
                raise RuntimeError(f"Saved run metadata mismatch: {path.name}; file preserved")
            best = row.get("best_cost")
            assert row["found_feasible"] == (best is not None)
            assert row["found_optimum"] == (best == reference["optimum"])
            assert best is None or best >= reference["optimum"]
            saved_jobs.add(job)
        completed = len(saved_jobs)
        pending = [j for j in jobs if j not in saved_jobs]
        print(f"{solver}: total={len(jobs)}, saved={completed}, missing={len(pending)}; repeats=3", flush=True)
        if not pending:
            summarize(solver, data)
            return
        client = None
        token = ""
        if solver == "toshiba":
            import amplify
            token = (os.environ.get("TOSHIBA_SQBM_TOKEN") or getpass("Toshiba API token (gizli): ")).strip()
            if not token:
                raise RuntimeError("Token is empty")
            client = amplify.ToshibaSQBM2Client()
            client.token = token
            if url := os.environ.get("TOSHIBA_SQBM_URL"):
                parsed = urlsplit(url)
                if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
                    raise RuntimeError("TOSHIBA_SQBM_URL must be an HTTPS endpoint")
                client.url = url
        failures = []
        active = None
        cache = None
        current_count = 0
        bar = tqdm(total=len(jobs), initial=completed, desc=solver, unit="run", dynamic_ncols=True,
                   bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}")
        try:
            for case_id, model, budget, repeat in pending:
                if limit is not None and current_count >= limit:
                    break
                bar.set_postfix_str(f"{case_id} {model} {budget} r{repeat+1}", refresh=True)
                case, reference = data[case_id]
                try:
                    key = (case_id, model)
                    if key != active:
                        cache = None
                        if active is not None:
                            del problem, bqm, prepared
                        gc.collect()
                        active = None
                        bar.set_postfix_str(f"BUILD {case_id} {model}", refresh=True)
                        started = time.perf_counter()
                        problem, bqm, coefficients = build(case, model)
                        size = dict(instance=case_id, family=case["family"], n=case["n"], model=model,
                                    variables=bqm.num_variables, couplings=bqm.num_interactions,
                                    build_seconds=time.perf_counter()-started, coefficients=coefficients, reused=False)
                        save(HERE / "sizes" / f"{case_id}__{model}.json", size)
                        if solver == "openjij":
                            prepared = prepare_openjij(bqm)
                        else:
                            from toshiba import export_qubo
                            prepared = export_qubo(bqm)
                        meta = dict(size, labels=prepared[0], bit_encoding="packbits-big-hex")
                        save(HERE / solver / "models" / f"{case_id}__{model}.json", meta)
                        cache = problem, bqm, prepared
                        active = key
                    problem, bqm, prepared = cache
                    bar.set_postfix_str(f"RUN {case_id} {model} {budget} r{repeat+1}", refresh=True)
                    if solver == "openjij":
                        result = sample_openjij(problem, model, bqm, prepared, case_id, budget, repeat,
                                                reference["optimum"], bar.set_postfix_str)
                    else:
                        result = sample_toshiba(client, problem, model, bqm, prepared, int(budget[:-1]), reference["optimum"])
                    result.update(metadata(case_id, case, reference, model, budget, repeat), reused=False,
                                  utc=datetime.now(timezone.utc).isoformat())
                    save(result_path(solver, case_id, model, budget, repeat), result)
                    current_count += 1
                    bar.update(1)
                    if current_count % 25 == 0:
                        summarize(solver, data)
                except Exception as error:
                    message = str(error).replace(token, "[redacted]") if token else str(error)
                    failure = dict(instance=case_id, model=model, budget=budget, repeat=repeat,
                                   error=type(error).__name__ + ": " + message)
                    failures.append(failure)
                    save(HERE / solver / "errors" / f"{case_id}__{model}__{budget}__r{repeat}.json", failure)
                    tqdm.write(f"FAILED {case_id} {model} {budget} r{repeat+1}: {failure['error']}")
                    # Stop on cloud errors to avoid a cascade of billed submissions;
                    # completed jobs remain saved and will be skipped on restart.
                    raise RuntimeError(failure["error"]) from None
        finally:
            bar.close()
            report = summarize(solver, data)
            print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "status", "openjij", "toshiba"))
    parser.add_argument("--limit", type=int, help="Only this many NEW runs (for a local pilot)")
    parser.add_argument("--cases", nargs="+", help="Optional subset of instance IDs")
    parser.add_argument("--models", nargs="+", choices=MODELS, help="Run only these models; other runs remain pending")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "status":
        data = cases()
        print(json.dumps({s: summarize(s, data) for s in ("openjij", "toshiba")}, indent=2))
        save(HERE / "plan.json", dict(instances=list(data), models=MODELS, repeats=3,
             solver_instance_count=51, size_instance_count=106,
             solver_families=["grid_narrow","regular3","er60","SteinLib B"],
             synthetic_sizes=[12,20,32], runs_per_solver=len(plan("openjij",data))))
    else:
        execute(args.stage, args.limit, args.cases, args.models)


if __name__ == "__main__":
    main()
