"""Local preflight; sends NO Toshiba requests and creates no benchmark runs."""
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch
import json
import random
import time

import benchmark as b
import lucas
import amplify


def main():
    checks = []
    large = b.legacy.SteinerTree([str(i) for i in range(64)],
             [(str(i),str(i+1),10) for i in range(63)], ["0","63"])
    with b.np.errstate(over="raise"):
        for name, kind, expected in (("Lucas","arc",40320),("Chitty","x",630),("CO","e",1260)):
            sample = {}
            for u,v,_ in large.edges:
                if name == "Lucas":
                    sample.update({(kind,a,c,i):b.np.uint8(1) for a,c in ((u,v),(v,u)) for i in range(1,33)})
                elif name == "Chitty":
                    sample[(kind,u,v)] = b.np.uint8(1)
                else:
                    sample.update({(kind,a,c):b.np.uint8(1) for a,c in ((u,v),(v,u))})
            assert b.objective(large,name,sample) == expected
    checks.append(dict(test="objective uint8 overflow regression for all three encodings",passed=True))
    # Exhaustive minima for the newly introduced depth formulation.
    for edges, terminals in [([("r", "s", 2), ("s", "t", 3)], ["r", "t"]),
                             ([("r", "s", 2), ("s", "t", 3), ("r", "t", 7)], ["r", "t"]),
                             ([("r", "s", 2), ("s", "t", 3), ("r", "t", 7)], ["r", "s", "t"])]:
        problem = b.legacy.SteinerTree(["r", "s", "t"], edges, terminals)
        optimum = b.legacy.exact_subset(problem)
        penalty = b.legacy.upper_bound(problem)[0]+1
        model = lucas.build(problem, penalty)
        minima = b.dimod.ExactSolver().sample(model).lowest()
        assert all(abs(row.energy-optimum) < 1e-6 and b.decode(problem, "Lucas", row.sample) == (True,optimum)
                   for row in minima.data(["energy", "sample"]))
        checks.append(dict(test="Lucas exhaustive optimum", terminals=terminals, variables=len(model.variables), optimum=optimum))
    from compare_chitty import validate
    validate()
    checks.append(dict(test="Chitty published witness and exhaustive tiny optimum", passed=True))
    # Exercise the actual fixed-work measurement/packing/JSON path separately
    # from the production run directory.
    problem = b.legacy.SteinerTree(["r", "s", "t"],
              [("r", "s", 2), ("s", "t", 3), ("r", "t", 7)], ["r", "t"])
    for name in ("CO", "Chitty", "Lucas"):
        if name == "CO":
            model = b.legacy.build(problem, name, 6)
        elif name == "Chitty":
            model = b.steiner_to_bqm_chitty(problem, 6, 6)
        else:
            model = lucas.build(problem, 6)
        measured = b.sample_openjij(problem, name, model, b.prepare_openjij(model),
                    "preflight_only", "work", 0, 5, lambda _: None)
        assert measured["eligible_reads"] == 100 and len(measured["reads"]) == 100
        json.dumps(measured, allow_nan=False)
        checks.append(dict(test="actual 100-read measurement and JSON serialization", model=name))
    data = b.cases()
    witness_cases = b.cases(all_instances=True)
    for case_id in ("study_grid_narrow_n12_0", "study_complete_n12_0"):
        case, reference = witness_cases[case_id]
        problem = b.legacy.problem_of(case)
        tree = b.nx.Graph()
        tree.add_weighted_edges_from(reference["tree_edges"])
        model = lucas.build(problem, b.legacy.upper_bound(problem)[0]+1)
        state = lucas.witness(problem, tree, model)
        assert model.energy(state) == reference["optimum"]
        assert b.decode(problem, "Lucas", state) == (True, reference["optimum"])
        labels, indexed, oj, beta = b.prepare_openjij(model)
        assert beta[0] > 0 and beta[1] > beta[0]
        rng = random.Random(42)
        for _ in range(5):
            bits = {i: rng.randrange(2) for i in range(len(labels))}
            assert abs(indexed.energy(bits)-oj.energy(bits)) < 1e-5
        result = b.openjij.SASampler().sample(oj, num_reads=1, num_sweeps=10,
                     beta_min=beta[0], beta_max=beta[1], seed=42)
        assert abs(result.first.energy-indexed.energy(result.first.sample)) < 1e-5
        from toshiba import export_qubo
        exported = export_qubo(model)
        client = amplify.ToshibaSQBM2Client()
        answer = amplify.solve(exported[2], client, dry_run=True, filter_solution=False)
        assert len(answer) == 0
        # Real response decoder through a mock transport with an optimal witness.
        export_labels, variables, _ = exported
        values = [state[label] for label in export_labels]
        solution = SimpleNamespace(values=None, objective=float(reference["optimum"]))
        mock_export = export_labels, SimpleNamespace(evaluate=lambda _: values), exported[2]
        class FakeResult(list):
            execution_time = timedelta(seconds=1)
            client_result = SimpleNamespace(id="local-validation", message="OK")
        with patch.object(amplify, "solve", return_value=FakeResult([solution])):
            decoded = b.sample_toshiba(client, problem, "Lucas", model, mock_export, 1, reference["optimum"])
        assert decoded["found_optimum"]
        checks.append(dict(test="Lucas optimal witness, OpenJij energy and Toshiba dry export/mock response",
                           instance=case_id, variables=model.num_variables, couplings=model.num_interactions))
    with patch.object(amplify, "solve", return_value=FakeResult([])):
        empty = b.sample_toshiba(client, None, "Chitty", None, ([], None, None), 1, 5)
    assert empty["no_candidates"] and not empty["found_feasible"] and not empty["found_optimum"]
    assert empty["best_cost"] is None and empty["gap_percent"] is None
    checks.append(dict(test="empty Toshiba response counts as unsuccessful completed run", passed=True))
    # Ensure the memory-conscious preparation preserves old sampling exactly.
    case = data["study_grid_narrow_n20_0"][0]
    for name in b.MODELS[:4]:
        problem, model, _ = b.build(case, name)
        old = b.legacy.prepare(model)
        new = b.prepare_openjij(model)
        assert old[0] == new[0] and old[3] == new[3] and old[1].is_equal(new[1])
        arguments = dict(num_reads=2, num_sweeps=100, beta_min=new[3][0], beta_max=new[3][1], seed=1234)
        a = b.openjij.SASampler().sample(old[2], **arguments)
        c = b.openjij.SASampler().sample(new[2], **arguments)
        assert b.np.array_equal(a.record.sample, c.record.sample)
        checks.append(dict(test="legacy OpenJij labels, coefficients, beta and seeded samples match", model=name))
    assert b.summarize("openjij", data)["reused"] == 972
    assert b.summarize("toshiba", data)["reused"] == 864
    # Repeat import proves idempotent checkpoint reuse, not just file presence.
    hashes = {p: b.sha(p) for solver in ("openjij", "toshiba") for p in (b.HERE/solver/"runs").glob("*.json")}
    b.import_legacy(data)
    assert all(b.sha(path) == value for path, value in hashes.items())
    checks.append(dict(test="saved run checkpoints unchanged on repeated import", checked=len(hashes), passed=True))
    b.save(b.HERE / "validation.json", dict(passed=True, cloud_jobs_sent=0, checks=checks))
    print("PASS: local preflight; Toshiba jobs sent: 0; benchmark runs created: 0", flush=True)


if __name__ == "__main__":
    main()
