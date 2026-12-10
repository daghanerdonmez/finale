# Implementation audit — 51-instance solver panel

Audit outcome: no structural discrepancy was found between the six implemented
QUBOs and the equations listed below. This is strong reproducible evidence, not
a claim of 100% universal or formally verified software correctness.

## Source correspondence

| Model | Mathematical source | Implementation checked |
|---|---|---|
| CO | Fowler thesis section 5.2.1, printed pp. 43-44; manuscript section 4 | Complete ordering, directed edge objective, edge-order agreement, every nonroot triangle, terminal parent square, global nonterminal coefficient n |
| COL | Manuscript section 5.5 applied to complete ordering | Same CO variables/terms, alpha = allowed outgoing degree + 1 |
| CH | Manuscript section 5 | Root removed before completion; minimum-fill with degree/fixed-index tie breaks; ordering variables on completion edges; triangle penalties only on completion triangles |
| CHL | Manuscript section 5.5 | CH plus local nonterminal coefficient; other terms unchanged |
| Chitty | Published chapter sections 3.2-3.5, printed pp. 95-97 | One binary undirected edge variable, one directed binary flow per nonroot terminal, binary capacity slacks in both directions, original edge-cost objective |
| Lucas | [Lucas 2014](https://arxiv.org/html/1302.5843v3#S8.SS2), eqs. 61-62 | Free root, vertex levels 0..floor(n/2), optional-node indicators, both directed arc orientations at levels 1..floor(n/2), redundant edge indicators; objective on directed depth arcs |

The user's current `main.tex` manuscript supplied in Downloads was used for
the CO/COL/CH/CHL comparison. The locally available Fowler thesis and published
Chitty/Lucas source PDFs were inspected as primary sources. They are not
redistributed in this repository.

The Chitty typeset text has inconsistent K vs K-1 wording after its equations.
The code uses one commodity per nonroot terminal, as the actual flow equations
and Fig. 1 example require. Its variable count is m(4t-3) for t TOTAL terminals;
the five-node, seven-edge, three-terminal example has 63 variables with slacks.

## Tests actually performed

`audit_formulations.py` implements an independent binary polynomial expander.
It does not call the production builders' constraint-expansion helpers. It
constructs expected variable domains and expands the published/manuscript
Hamiltonians, using x*x=x for binary variables.

- For all 51 instances and all six models, every variable, linear coefficient,
  quadratic coefficient and constant offset matches exactly: **306 complete
  coefficient comparisons**. Thus the polynomials agree on every binary
  assignment of each audited instance, including invalid states.
- Chordal completions are independently reconstructed with the specified
  minimum-fill tie rules, checked to contain every original nonroot edge and
  checked for chordality. Triangle terms are enumerated independently.
- CO is additionally compared with the separate Fowler implementation.
- Every known optimum tree is encoded in every model: **306 witnesses** have
  objective and QUBO energy equal to the independent reference optimum, and
  decode to the same valid tree cost. Lucas uses a tree center as its free root.
- Three small graph/terminal configurations are solved exhaustively for every
  model: **374,016 binary states**, with the minimum energy equal to the exact
  Steiner optimum, all constraint penalties nonnegative, and every zero-penalty
  state satisfying the model's native feasibility conditions.
- Existing `validate.py` additionally checks sampler energy preservation,
  seeded compatibility of old/new OpenJij preparation, Toshiba dry-run export
  and mock-response decoding, empty cloud results, checkpoint import
  idempotence and uint8-overflow regressions.
- Exact Chitty/Lucas model-size formulas match all 102 corresponding constructed
  QUBOs. Counts for all six models on all 106 size-study instances are available
  separately in `model_sizes_full.csv`, without sampling the large models.

To rerun from the repository root with the installed environment:

```sh
output/paper_benchmark_2026-12-10/.venv/bin/python output/paper_benchmark_2026-12-10/audit_formulations.py
output/paper_benchmark_2026-12-10/.venv/bin/python output/paper_benchmark_2026-12-10/validate.py
output/paper_benchmark_2026-12-10/.venv/bin/python output/paper_benchmark_2026-12-10/size_study.py
```

## Parameter and evaluation differences that must remain explicit

1. Fowler's thesis default penalty is (n-1)*max_edge_cost+1. This benchmark uses
   the current manuscript's common P=U+1 for all four ordering models, where U
   is a pruned-MST feasible upper bound. This is a stated parameter choice, not
   a change to the four penalty polynomials. The chosen P is sufficient under
   the manuscript's proof assumptions.
2. Chitty's published section 3.7 uses 100 annealing reads and searches weights
   in steps of 2. The inherited benchmark uses a bounded candidate list,
   short calibration budget and independent seeds. The QUBO equations match,
   but the calibration procedure and solver budgets are adaptations. Existing
   calibrated coefficients are retained with their results, not retroactively
   replaced by different coefficients. All native constraints are still encoded;
   empirically tuned weights are not claimed to guarantee a feasible ground state.
3. Chitty's zero-penalty selected subgraph can contain cycles/extraneous edges.
   Its native guarantee is terminal connectivity. The benchmark's direct-tree
   success metric is stricter and intentionally consistent with the existing
   paper. A zero-penalty connected cyclic graph must not be described as a
   failure of Chitty's mathematical constraints. No undocumented repair is used.
4. Lucas must retain its free root for the published depth bound. Fixing it to
   our chosen terminal without increasing the depth could exclude valid trees.
5. The early uint8 overflow affected objective/zero-penalty diagnostics for some
   new OpenJij reads. It did not affect sampler energies, selected-edge tree
   costs, feasibility/gap, or sampling time. `repair_objectives.py` recovers those
   diagnostics from saved bits with integer accumulation and keeps backups.

No long solver experiment or paid cloud submission was performed by this audit.
