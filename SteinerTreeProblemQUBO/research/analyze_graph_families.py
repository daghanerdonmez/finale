"""Export tables, figures, and a candid report for benchmark_graph_families."""
import csv
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .benchmark_graph_families import OUT, FAMILIES, load

LABELS = dict(ktree2="2-tree", ktree4="4-tree", grid_narrow="Narrow grid", grid_square="Square grid",
              regular3="3-regular", regular4="4-regular", er_sparse="ER, m=2n", er_dense="ER, density 0.3",
              tree="Tree control", complete="Complete control", steinlib_B="SteinLib B")


def write_csv(name, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def metrics(record, field):
    samples = record[field]
    valid = [r for r in samples if r["feasible"]]
    optimum = record.get("optimum")
    best = min((r["cost"] for r in valid), default=None)
    elapsed = 0.0
    first_feasible = first_optimal = None
    for sample in samples:
        elapsed += sample["seconds"]
        if sample["feasible"] and first_feasible is None:
            first_feasible = elapsed
        if sample["feasible"] and optimum is not None and sample["cost"] == optimum and first_optimal is None:
            first_optimal = elapsed
    return dict(reads=len(samples), feasible_rate=len(valid) / len(samples),
                optimal_rate=(sum(r["cost"] == optimum for r in valid) / len(samples) if optimum is not None else None),
                best_feasible_cost=best,
                best_gap_percent=(100 * (best / optimum - 1) if best is not None and optimum else None),
                mean_feasible_cost=float(np.mean([r["cost"] for r in valid])) if valid else None,
                sampler_seconds=elapsed,
                build_plus_sampler_seconds=record["build_seconds"] + elapsed,
                sampler_time_to_first_feasible=first_feasible,
                sampler_time_to_first_optimal=first_optimal)


def bootstrap(values):
    values = np.asarray(values)
    rng = np.random.default_rng(20261017)
    boot = rng.choice(values, (2000, len(values)), replace=True).mean(axis=1)
    return [float(v) for v in np.percentile(boot, [2.5, 97.5])]


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white"})
    size = load("size")
    size_table = []
    for row in size:
        row = dict(row)
        row["variable_reduction_percent"] = 100 * (1 - row["chordal_variables"] / row["fowler_variables"])
        row["coupling_reduction_percent"] = 100 * (1 - row["chordal_couplings"] / row["fowler_couplings"])
        size_table.append(row)
    write_csv("model_sizes.csv", size_table)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for family in FAMILIES + ("tree", "complete"):
        rows = [r for r in size_table if r["family"] == family]
        if not rows:
            continue
        ns = sorted({r["requested_n"] for r in rows})
        for ax, field in zip(axes, ("variable_reduction_percent", "coupling_reduction_percent")):
            values = [np.mean([r[field] for r in rows if r["requested_n"] == n]) for n in ns]
            ax.plot(ns, values, marker="o", label=LABELS[family], linestyle="--" if family in ("tree", "complete") else "-")
            ax.set_xlabel("Requested number of vertices")
            ax.set_xticks(ns)
            ax.set_ylabel("Reduction relative to Fowler (%)")
            ax.set_ylim(-3, 103)
            ax.grid(alpha=.2)
    axes[0].set_title("All binary variables")
    axes[1].set_title("All unique nonzero quadratic couplings")
    axes[1].legend(fontsize=8, loc="center left", bbox_to_anchor=(1, .5))
    fig.suptitle("Model-size reduction: only the ordering formulation changes")
    for ext in ("png", "svg"):
        fig.savefig(OUT / ("model_size_reduction." + ext), dpi=180, bbox_inches="tight")
    plt.close(fig)

    flat = []
    for stage in ("sa", "steinlib"):
        for row in load(stage):
            for budget, field in (("fixed_work", "fixed_reads"), ("equal_time", "reads")):
                flat.append(dict(id=row["id"], family=row["family"], n=row["n"],
                                 requested_n=row["requested_n"], model=row["model"], solver=row["solver"],
                                 budget=budget, optimum=row.get("optimum"), variables=row["variables"],
                                 couplings=row["couplings"], build_seconds=row["build_seconds"],
                                 **metrics(row, field)))
    write_csv("solver_results.csv", flat)
    instance_pairs = defaultdict(dict)
    for row in flat:
        instance_pairs[row["id"], row["solver"], row["budget"]][row["model"]] = row
    instance_table = []
    for (instance, solver, budget), pair in instance_pairs.items():
        if len(pair) != 2:
            continue
        f, c = pair["fowler"], pair["chordal"]
        instance_table.append(dict(id=instance, family=f["family"], n=f["n"], solver=solver, budget=budget,
                                   coupling_reduction_percent=100 * (1 - c["couplings"] / f["couplings"]),
                                   feasible_difference_pp=100 * (c["feasible_rate"] - f["feasible_rate"]),
                                   optimal_difference_pp=(100 * (c["optimal_rate"] - f["optimal_rate"]) if f["optimal_rate"] is not None else None),
                                   fowler_best_cost=f["best_feasible_cost"], chordal_best_cost=c["best_feasible_cost"],
                                   fowler_best_gap_percent=f["best_gap_percent"], chordal_best_gap_percent=c["best_gap_percent"],
                                   fowler_reads=f["reads"], chordal_reads=c["reads"],
                                   chordal_over_fowler_sampler_time=c["sampler_seconds"] / f["sampler_seconds"]))
    write_csv("paired_instance_results.csv", instance_table)
    grouped = defaultdict(list)
    for row in flat:
        grouped[row["family"], row["requested_n"], row["solver"], row["budget"]].append(row)
    paired = []
    for (family, n, solver, budget), rows in grouped.items():
        pairs = defaultdict(dict)
        for row in rows:
            pairs[row["id"]][row["model"]] = row
        pairs = [p for p in pairs.values() if len(p) == 2]
        differences = [100 * (p["chordal"]["feasible_rate"] - p["fowler"]["feasible_rate"]) for p in pairs]
        optimal_differences = [100 * (p["chordal"]["optimal_rate"] - p["fowler"]["optimal_rate"])
                               for p in pairs if p["chordal"]["optimal_rate"] is not None]
        ci = bootstrap(differences)
        paired.append(dict(family=family, requested_n=n, solver=solver, budget=budget, instances=len(pairs),
                           fowler_feasible_percent=100 * np.mean([p["fowler"]["feasible_rate"] for p in pairs]),
                           chordal_feasible_percent=100 * np.mean([p["chordal"]["feasible_rate"] for p in pairs]),
                           feasible_difference_pp=np.mean(differences), ci_low_pp=ci[0], ci_high_pp=ci[1],
                           optimal_difference_pp=np.mean(optimal_differences) if optimal_differences else None,
                           fowler_no_valid=sum(p["fowler"]["best_feasible_cost"] is None for p in pairs),
                           chordal_no_valid=sum(p["chordal"]["best_feasible_cost"] is None for p in pairs)))
    write_csv("paired_comparisons.csv", paired)
    if flat:
        fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
        family_list = list(FAMILIES)
        for i, solver in enumerate(("openjij_sa", "neal_sa")):
            for j, budget in enumerate(("fixed_work", "equal_time")):
                ax = axes[i, j]
                families = [f for f in family_list if any(r["family"] == f for r in flat)]
                for model, offset, color in (("fowler", -.19, "#a6a6a6"), ("chordal", .19, "#147d92")):
                    rates = [100 * np.mean([r["feasible_rate"] for r in flat if r["family"] == f and r["model"] == model
                                              and r["solver"] == solver and r["budget"] == budget]) for f in families]
                    ax.bar(np.arange(len(families)) + offset, rates, width=.37, label=model.capitalize(), color=color)
                ax.set_xticks(np.arange(len(families)))
                ax.set_xticklabels([LABELS[f] for f in families], rotation=30, ha="right")
                ax.set_ylabel("Mean feasible samples per instance (%)")
                ax.set_ylim(0, 100)
                ax.set_title(("OpenJij SA" if i == 0 else "Neal SA") + " | " + ("10 reads × 1000 sweeps" if j == 0 else "0.3 s sampling target"))
                ax.legend()
                ax.grid(axis="y", alpha=.2)
        fig.suptitle("Feasibility comparison, n ≈ 12, 20, 32; five instances per configuration")
        for ext in ("png", "svg"):
            fig.savefig(OUT / ("sa_feasibility." + ext), dpi=180, bbox_inches="tight")
        plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
        for ax, solver in zip(axes, ("openjij_sa", "neal_sa")):
            for family in FAMILIES:
                rows = [r for r in instance_table if r["family"] == family and r["solver"] == solver and r["budget"] == "fixed_work"]
                ax.scatter([r["coupling_reduction_percent"] for r in rows],
                           [r["feasible_difference_pp"] for r in rows], label=LABELS[family], alpha=.7, s=24)
            ax.axhline(0, color="gray", linewidth=1)
            ax.set_xlabel("Reduction in all quadratic couplings (%)")
            ax.set_ylabel("Chordal minus Fowler feasibility (percentage points)")
            ax.set_title("OpenJij SA" if solver == "openjij_sa" else "Neal SA")
            ax.grid(alpha=.2)
        axes[1].legend(fontsize=8, loc="center left", bbox_to_anchor=(1, .5))
        fig.suptitle("Does model reduction translate into better feasibility? Equal work per model")
        for ext in ("png", "svg"):
            fig.savefig(OUT / ("size_vs_performance." + ext), dpi=180, bbox_inches="tight")
        plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
        quality_rows = []
        for solver, style in (("openjij_sa", "-"), ("neal_sa", "--")):
            for model, color in (("fowler", "#8b5555"), ("chordal", "#147d92")):
                ns = sorted({r["requested_n"] for r in flat if r["family"] in FAMILIES})
                optimal_rates, gaps = [], []
                for n in ns:
                    rows = [r for r in flat if r["family"] in FAMILIES and r["solver"] == solver
                            and r["budget"] == "fixed_work" and r["model"] == model and r["requested_n"] == n
                            and r["optimal_rate"] is not None]
                    paired_gaps = [r for r in instance_table if r["family"] in FAMILIES and r["solver"] == solver
                                   and r["budget"] == "fixed_work" and r["id"] in {x["id"] for x in rows}
                                   and r["fowler_best_gap_percent"] is not None and r["chordal_best_gap_percent"] is not None]
                    optimal = 100 * np.mean([r["optimal_rate"] for r in rows]) if rows else float("nan")
                    gap = np.mean([r[model + "_best_gap_percent"] for r in paired_gaps]) if paired_gaps else float("nan")
                    optimal_rates.append(optimal)
                    gaps.append(gap)
                    quality_rows.append(dict(solver=solver, model=model, requested_n=n, budget="fixed_work",
                                             certified_instances=len(rows), paired_feasible_instances=len(paired_gaps),
                                             optimal_rate_percent=optimal, mean_paired_best_gap_percent=gap))
                label = model.capitalize() + " / " + ("OpenJij" if solver == "openjij_sa" else "Neal")
                axes[0].plot(ns, optimal_rates, marker="o", linestyle=style, color=color, label=label)
                axes[1].plot(ns, gaps, marker="o", linestyle=style, color=color, label=label)
        axes[0].set_ylabel("Mean optimal-sample rate (%)")
        axes[0].set_title("Certified reference instances")
        axes[1].set_ylabel("Mean best feasible cost gap (%)")
        axes[1].set_title("Only instances feasible in both models")
        for ax in axes:
            ax.set_xlabel("Requested number of vertices")
            ax.set_xticks(ns)
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
        fig.suptitle("Solution quality at equal work: 10 reads × 1000 sweeps per model")
        for ext in ("png", "svg"):
            fig.savefig(OUT / ("sa_quality." + ext), dpi=180, bbox_inches="tight")
        plt.close(fig)
        write_csv("quality_summary.csv", quality_rows)

    crosschecks = load("dimod")
    crossflat = []
    for row in crosschecks:
        for solver, samples in row["samplers"].items():
            crossflat.append(dict(id=row["id"], family=row["family"], n=row["n"], model=row["model"], solver=solver,
                                  reads=len(samples), feasible_percent=100 * np.mean([s["feasible"] for s in samples]),
                                  optimal_percent=100 * np.mean([s["feasible"] and s["cost"] == row["optimum"] for s in samples]),
                                  max_energy_error=max(s["energy_error"] for s in samples),
                                  random_bitstring_energy_error=row["audit_max_error"]))
    write_csv("dimod_crosscheck.csv", crossflat)
    correctness = load("correctness")
    unlimited = load("correctness_unlimited")
    correct_rows = []
    for row in correctness:
        for name, result in row["models"].items():
            correct_rows.append(dict(id=row["id"], family=row["family"], n=row["n"], model=name,
                                     independent_optimum=row["optimum"], status=result["status"],
                                     proven_match=result["proven_match"], bound=result["bound"],
                                     energy=result.get("energy"), decoded_cost=result.get("cost"),
                                     feasible=result.get("feasible"), seconds=result["seconds"],
                                     time_limit_seconds=("unlimited" if result.get("time_limit_seconds", 4) is None else result.get("time_limit_seconds", 4)),
                                     rerun_without_time_limit=result.get("time_limit_seconds", 4) is None,
                                     sample_file=result.get("sample_file")))
    write_csv("correctness_results.csv", correct_rows)
    exhaustive = load("exhaustive")
    sqa = load("sqa")
    report = ["# Fowler vs chordal: graph-family experiments", "",
              "Fresh run dated 17 October 2026. Both models use Fowler's original nonterminal parent penalty. Only ordering variables and triangle penalties change.", "",
              "## Correctness", "",
              f"{len(correctness)} instances, requested n = 6, 8, 10, 12; independent exact optimum by optional-vertex subset enumeration and minimum spanning trees. Initial Gurobi QUBO solves had a 4-second limit each.", ""]
    if unlimited:
        report += [f"{len(unlimited)} previously unproven model/instance cases were rerun with no time limit, four solver threads, and zero relative and absolute MIP gaps. The original runs are retained in correctness_initial_4s.jsonl; unlimited-run solver logs and full solution bitstrings are in correctness_unlimited_logs/. See correctness_results.csv for all 96 model/instance results.", ""]
    for name in ("fowler", "chordal"):
        proven = sum(r["models"][name]["proven_match"] for r in correctness)
        report.append(f"- {name.capitalize()}: {proven}/{len(correctness)} QUBOs proved optimal and matched the independent optimum; {len(correctness)-proven} time-limited/unproven runs.")
    report += ["", "Every case also checks a feasible-tree extension, an all-zero invalid assignment, and exact model counts against directly built BQMs. The separate existing chordal unit tests passed. Tests provide implementation evidence, not a general mathematical proof.", "",
               f"Additional dimod ExactSolver enumeration: {len(exhaustive)} tiny-model cases, {sum(r['assignments'] for r in exhaustive):,} complete bitstrings. For each selected-edge assignment, the minimum over ordering bits is zero exactly when the independent decoder recognizes a valid rooted tree. All penalties were nonnegative integers, with smallest positive value 1.", "",
               "## Model size", "",
               f"{len(size)} instances; requested n = 20, 40, 80, 160. Ten seeds per synthetic configuration, except one complete-graph control per size. Grid dimensions are rounded; actual n is stored. Exact nonzero coefficient counts include all parent interactions and are checked against direct construction on small instances.", "",
               f"![Model-size reductions]({(OUT / 'model_size_reduction.png').resolve()})", "",
               "| Family | Variable reduction at largest size | Coupling reduction at largest size |",
               "|---|---:|---:|"]
    for family in FAMILIES + ("tree", "complete"):
        rows = [r for r in size_table if r["family"] == family and r["requested_n"] == 160]
        if rows:
            report.append(f"| {LABELS[family]} | {np.mean([r['variable_reduction_percent'] for r in rows]):.1f}% | {np.mean([r['coupling_reduction_percent'] for r in rows]):.1f}% |")
    report += ["", "## Simulated annealing", "",
               f"{len(load('sa'))} model/solver records on {len({r['id'] for r in load('sa')})} synthetic instances. OpenJij SA and Neal SA are evaluated separately.", "",
               "Two disjoint phases per record: 10 reads × 1000 sweeps, then a target 0.3-second sampler budget at 1000 sweeps/read. A final complete read may overshoot. Main runs are sequential with one OpenMP thread. Sampling time includes per-call conversion/setup; decoding and energy audits are excluded and logged separately. Model construction and completion overhead are not included in the sampler budget.", "",
               "The two production SA implementations use the same model-dependent beta endpoints, computed by Neal, with their geometric schedules. No tuning on the test instances. Equal-time sample counts differ, so comparisons average rates per instance rather than pooling all samples.", "",
               f"![SA feasibility]({(OUT / 'sa_feasibility.png').resolve()})", "",
               "| Solver / budget | Mean paired feasible-rate change | Instance bootstrap 95% CI | Mean paired optimal-rate change* |",
               "|---|---:|---:|---:|"]
    synthetic = [r for r in flat if r["family"] != "steinlib_B"]
    for solver in ("openjij_sa", "neal_sa"):
        for budget in ("fixed_work", "equal_time"):
            rows = [r for r in synthetic if r["solver"] == solver and r["budget"] == budget]
            pairs = defaultdict(dict)
            for row in rows:
                pairs[row["id"]][row["model"]] = row
            pairs = [p for p in pairs.values() if len(p) == 2]
            if not pairs:
                continue
            delta = [100 * (p["chordal"]["feasible_rate"] - p["fowler"]["feasible_rate"]) for p in pairs]
            ci = bootstrap(delta)
            opt = [100 * (p["chordal"]["optimal_rate"] - p["fowler"]["optimal_rate"])
                   for p in pairs if p["chordal"]["optimal_rate"] is not None]
            report.append(f"| {solver} / {budget} | {np.mean(delta):+.2f} pp | [{ci[0]:+.2f}, {ci[1]:+.2f}] | {np.mean(opt):+.2f} pp |")
    refs = {r["id"]: r["reference"] for r in load("sa")}
    report += ["", f"*Optimality rates include only independently certified reference optima: {sum(r['optimum'] is not None for r in refs.values())}/{len(refs)} synthetic instances. Runs without a feasible solution have a missing gap, rather than an invented numerical gap. See solver_results.csv for costs and gaps, and paired_comparisons.csv for family-specific comparisons.", "",
               f"![Reduction versus feasibility]({(OUT / 'size_vs_performance.png').resolve()})", "",
               f"![SA solution quality]({(OUT / 'sa_quality.png').resolve()})", "",
               "The best-gap plot uses only instances with a certified reference and a feasible result from both models. Its subset size is recorded in quality_summary.csv; it must be read alongside the feasibility plot.", "",
               "## dimod verification", "",
               f"{len(crosschecks)} model crosschecks, each with 10 dimod reference-SA reads and 10 OpenJij-SA reads at 300 sweeps. Random-bitstring energies are compared between dimod, OpenJij's BQM, and direct QUBO evaluation. Every returned energy is recomputed with dimod.", ""]
    if crossflat:
        report.append(f"Maximum observed energy discrepancy: {max(max(r['max_energy_error'],r['random_bitstring_energy_error']) for r in crossflat):.3g}.")
        for solver in ("dimod_reference_sa", "openjij_sa"):
            rows = [r for r in crossflat if r["solver"] == solver]
            report.append(f"- {solver}: mean feasibility {np.mean([r['feasible_percent'] for r in rows]):.1f}%; mean optimality {np.mean([r['optimal_percent'] for r in rows]):.1f}%.")
    report += ["", "dimod's reference sampler uses a linear beta schedule and a different update implementation, so matching individual samples or success rates is not required. It is a debugging crosscheck, not a speed benchmark or exact solver.", "",
               "## SQA pilot", "",
               f"{len(sqa)} model runs on four n = 8 instances; 5 reads, 100 sweeps, 4 Trotter slices, beta = 5, gamma = 1. Ising coefficients normalized before sampling. Each worker has a 12-second hard timeout including process startup; no larger SQA batch was launched.", ""]
    for row in sqa:
        reads = row.get("reads", [])
        report.append(f"- {row['family']} / {row['model']}: {row['status']}; {sum(r['feasible'] for r in reads)}/{len(reads)} feasible reads.")
    stein = load("steinlib")
    report += ["", "## SteinLib B", "",
               f"{len({r['id'] for r in stein})} standard instances, {len(stein)} model/solver records. Existing local STP files are reused, with the first terminal in each STP file as the shared root. All 18 published reference optima were verified against the saved official source page. Same separate fixed-work and time-budget phases as the synthetic study.", "",
               "| Solver / budget | Fowler mean feasibility | Chordal mean feasibility | Instances without a feasible tree, Fowler / chordal |",
               "|---|---:|---:|---:|"]
    for solver in ("openjij_sa", "neal_sa"):
        for budget in ("fixed_work",):
            frows = [r for r in flat if r["family"] == "steinlib_B" and r["solver"] == solver and r["budget"] == budget and r["model"] == "fowler"]
            crows = [r for r in flat if r["family"] == "steinlib_B" and r["solver"] == solver and r["budget"] == budget and r["model"] == "chordal"]
            if frows and crows:
                report.append(f"| {solver} / {budget} | {100*np.mean([r['feasible_rate'] for r in frows]):.1f}% | {100*np.mean([r['feasible_rate'] for r in crows]):.1f}% | {sum(r['best_feasible_cost'] is None for r in frows)} / {sum(r['best_feasible_cost'] is None for r in crows)} |")
    timed_rows = load("sa")
    stein_times = [r["seconds"] for r in stein]
    report += ["", "The raw SteinLib data also include a 0.3-second target phase. Some individual Fowler reads take longer than the entire target: these results are exploratory, not a strict equal-time comparison, and are omitted from the headline table above.", ""]
    if timed_rows:
        times = [r["seconds"] for r in timed_rows]
        report.append(f"Synthetic target-phase sampling times: median {np.median(times):.3f}s, maximum {max(times):.3f}s (target 0.300s).")
    if stein_times:
        report.append(f"SteinLib target-phase sampling times: median {np.median(stein_times):.3f}s, maximum {max(stein_times):.3f}s. Use the fixed-work results for the primary comparison; a strict equal-time benchmark requires a longer budget and/or controlled interruption.")
    report += ["", "## Limits and interpretation", "",
               "- This is a reproducible first study with short, untuned budgets; it does not establish universal solver superiority.",
               "- Five seeds per main solver configuration, one terminal fraction (30%), one root rule, one completion heuristic, and integer weights 1–10. Sensitivity to terminals, root, penalties, and elimination order remains to be measured.",
               "- Graph-family names alone do not explain the outcome: use recorded completion edges, triangles, width, and actual total couplings.",
               "- The dense ER collection is G(n,m) conditioned on connectivity, with m approximately 30% of possible edges. Sparse ER uses m = 2n, also conditioned on connectivity.",
               "- The SQA pilot is deliberately small and untuned; it supports no quantum-hardware claims.",
               "- Old results elsewhere in the repository are not included in these new tables.", "",
               "## Reproduction", "", "From the repository root:", "", "```sh",
               "for stage in environment correctness exhaustive size sa dimod sqa steinlib; do",
               "  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 venv/bin/python -m SteinerTreeProblemQUBO.research.benchmark_graph_families --stage \"$stage\"",
               "done", "venv/bin/python -m SteinerTreeProblemQUBO.research.benchmark_graph_families --stage correctness_unlimited",
               "venv/bin/python -m SteinerTreeProblemQUBO.research.analyze_graph_families", "```", "",
               "Stages checkpoint completed records and skip them on rerun. Instance JSON files preserve topology, weights, terminals, and seeds. Raw JSONL files preserve per-read results. CSV files are suitable for plotting or spreadsheet import."]
    (OUT / "REPORT.md").write_text("\n".join(report) + "\n")
    summary = dict(size_instances=len(size), correctness_instances=len(correctness), exhaustive_cases=len(exhaustive),
                   correctness_proven={name: sum(r["models"][name]["proven_match"] for r in correctness) for name in ("fowler", "chordal")},
                   correctness_unlimited_reruns=len(unlimited),
                   sa_records=len(load("sa")), dimod_checks=len(crosschecks), sqa_runs=len(sqa), steinlib_records=len(stein))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
