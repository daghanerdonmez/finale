# Paper benchmark extension — 3 repeats

51 solver instances, verified reference optima, six models: CO, COL, CH, CHL,
Chitty, Lucas. Each solver has 1,836 run slots. Existing compatible runs are
imported with provenance; no sampling is performed by `prepare` or `status`.

The solver panel is exactly 5 instances of each grid / 3-regular / dense ER
family at n=12,20,32 (45 instances), plus SteinLib b01-b06 (6 instances).
The n=64, 2-tree and complete-graph solver runs are excluded from this plan and
solver summaries. Any previously completed excluded runs remain untouched on
disk. All six models are included by default; no `--models` filter is needed.
The separate size study retains all 106 instances and all six models.

## Ubuntu desktop (GitHub checkout)

Inside your existing `finale` checkout:

```sh
git pull --ff-only
bash output/paper_benchmark_2026-12-10/run_toshiba_ubuntu.sh
```

This command restores the seed snapshot, installs Python 3.13 locally if needed
using [uv's official installer](https://docs.astral.sh/uv/getting-started/installation/)
(requires curl or wget, no sudo), installs dependencies, displays saved/pending
counts and asks for the Toshiba token privately. Keep the terminal/session open
and disable desktop suspend for the run. Stop any Toshiba benchmark on the other
computer before starting this one: checkpoints are local, not synchronized live.
For setup without submitting jobs, append `--setup-only`.

Once finished, bundle results to bring back:

```sh
output/paper_benchmark_2026-12-10/.venv/bin/python output/paper_benchmark_2026-12-10/collect_toshiba.py
```

The printed `.tar.gz` file contains Toshiba outputs, label metadata and weights.

## Manual setup on another computer

From the repository root, after `git pull` (or cloning the repository):

```sh
python3.13 output/paper_benchmark_2026-12-10/setup.py
output/paper_benchmark_2026-12-10/.venv/bin/python -u output/paper_benchmark_2026-12-10/benchmark.py toshiba
```

Python 3.13 is required for the pinned environment. The setup restores the
106 instances, verified optima, legacy raw data/provenance and saved run
checkpoints from `seed_data.tar.gz` (counts in `seed_manifest.json`), verifies file checksums, creates the local
virtual environment and installs pinned dependencies. No token or virtual
environment is committed. Existing local run files are preserved on repeated
setup. Do not run `prepare` again; the prepared state is already included.

The archive is a starting snapshot. Results produced later on either computer
remain local until explicitly transferred. After the Toshiba run, retain the
whole `output/paper_benchmark_2026-12-10/toshiba/` directory and any new `weights/`
files so they can be merged back with the OpenJij results.
The 51 panel's Chitty coefficients are prepared in the snapshot. If an existing
Ubuntu calibration differs, setup preserves it and records the difference in
`setup_weight_conflicts.json`; saved runs are never silently relabeled as using
different coefficients. Retain that report with the result bundle.

## Run from a separate Terminal

Change directory to this folder, then run:

```sh
caffeinate -i .venv/bin/python -u benchmark.py openjij
```

For Toshiba, in a second Terminal in this folder:

```sh
caffeinate -i .venv/bin/python -u benchmark.py toshiba
```

The Toshiba command privately prompts for the API token. The token is not
persisted. An optional HTTPS endpoint can be provided in `TOSHIBA_SQBM_URL`.
An existing `TOSHIBA_SQBM_TOKEN` is also supported. No token is included in files
or command examples. No Toshiba jobs were submitted during preparation.

Progress bars show completed/total runs, percent, elapsed time and estimated
remaining time. The postfix identifies BUILD/RUN, instance, model, budget and
repeat; long OpenJij batches also report read progress. ETA is based on new run
completions and becomes more useful after several runs; large Lucas instances
and Toshiba network/queue latency can change it significantly.

To defer the expensive Lucas runs without changing any budgets or deleting
results, append `--models CO COL CH CHL Chitty` to the OpenJij command. Lucas
remains pending and can later be run with `--models Lucas`. Fixed-work Lucas
runs on large dense graphs can take several minutes each; a transient progress
bar ETA extrapolated from one such run is not a reliable total estimate.

If upgrading from the initial runner after a uint8 overflow warning, stop the
local OpenJij process and run `.venv/bin/python repair_objectives.py` in this
directory before resuming. It recalculates objective/zero-penalty diagnostics
from saved bits using int64, backs up changed files, and never repeats sampling.
Feasibility, tree costs, gaps and measured sampling times are unaffected.

Run either command again after Ctrl+C or a failure to resume. Each completed
run is atomically checkpointed; the current interrupted run is repeated.
Per-solver locks prevent two copies of the same benchmark running together.
The two different solvers may run in separate terminals, but concurrent Toshiba
QUBO construction/calibration can affect local fixed-time OpenJij measurements;
for consistent local sampling conditions, run them sequentially.

```sh
.venv/bin/python benchmark.py status
```

Optional short user-run pilot (only missing runs; still saved as real results):

```sh
caffeinate -i .venv/bin/python -u benchmark.py openjij --limit 6
```

## Budgets and reuse

- OpenJij 0.12.2: one CPU thread, 1,000 sweeps/read, geometric beta schedule,
  semantic variable ordering, the same paired seed rule as the old study.
  Fixed work = 100 reads. Fixed time = 2 sampling seconds, excluding build,
  preparation and validation. A read completing after the deadline is retained
  in raw data but ineligible for success counts. Zero eligible reads is a
  recorded unsuccessful run, not a successful over-budget sample.
- Toshiba SQBM+ V2 via Amplify 1.7.3: 1 and 5 solver seconds, maxout=10.
  The solver-time limit is not a local wall-time limit.
- Each instance/model/budget uses three repeats, represented as r0-r2 internally
  and r1-r3 in progress messages. Legacy Toshiba r1-r3 is mapped accordingly.
- OpenJij: 864 original ordering runs + 108 matched Chitty timed runs imported;
  **972 legacy saved, 864 pending before additional new results** in the 51 panel.
- Toshiba: **864 legacy saved, 972 pending before additional new results**.
- More recent compatible runs are also preserved: use `status` for actual counts
  on each computer. The new seed snapshot includes 30 additional in-panel
  OpenJij runs (1,002 saved, 834 pending); Ubuntu may have additional local jobs.
- Legacy source hashes, package versions, optimum costs, repeat/budget metadata,
  and Chitty seeds/weights are checked on import. Original raw results remain
  unchanged. The differently seeded ten-repeat exploratory Chitty study and
  different-budget October studies are not substituted for matched runs.

## Models and evaluation

CO/COL/CH/CHL use the old source and P=pruned-MST upper bound + 1. Chitty retains
its legacy calibrated penalty pair for existing instances. For new instances,
the same independent-seed calibration procedure and candidate list from the
legacy Chitty comparison are used once and saved in `weights/`. A per-instance
lock makes the two solvers share the chosen coefficients. Calibration time is
excluded from benchmark sampling time. The published slack-variable Chitty
formulation is used, not the exploratory slack-free variant.

Lucas implements [Lucas 2014, section 8.2, eqs. 61-62](https://arxiv.org/html/1302.5843v3#S8.SS2),
B=1 and P=U+1, free root and maximum depth floor(n/2). The root is deliberately
not fixed to the chosen terminal: that would invalidate this published depth
bound for some trees. Graph/tree costs remain directly comparable. The objective
is the published sum over depth-indexed directed arcs, not the redundant edge
indicator variables. Lucas can require substantially more memory and build time
than the other models; only one model is cached per solver process.

Primary success uses directly selected feasible trees, matching the legacy
paper metrics: rooted arborescence for ordering models, undirected tree with all
terminals for Chitty/Lucas. Cyclic connected Chitty outputs are not silently
repaired or counted as direct trees. New runs retain packed assignments and
separate QUBO objective/penalty information for later analyses; the old Chitty
matched comparison contains aggregate results, with no raw assignments.

## Files

- `protocol.json`, `plan.json`, `reuse_audit.json`: frozen configuration, hashes,
  instance IDs, reused and missing counts. Inputs are the original instance files
  and `../verified_optima_2026-12-10/`.
- `openjij/runs/`, `toshiba/runs/`: one atomic result per run, including failed
  solution attempts. Reused results point to the old immutable raw file and hash.
- `<solver>/models/`: variable label order, dimensions, coefficients and bit
  encoding for decoding new raw results.
- `<solver>/summary.csv`, `<solver>/status.json`: refreshed every 25 new runs,
  on exit, or by `status`.
- `sizes/`, `model_sizes.csv`: old four-model sizes plus counts as models are built.
- `model_sizes_full.csv`: complete 106-instance x six-model size study, 636 rows.
  `size_study.py` uses exact coefficient-support counts for Chitty/Lucas, checked
  against all 102 independently audited constructed QUBOs in the solver panel.
- `FORMULATION_AUDIT.md`, `formulation_audit.json`, `audit_formulations.py`:
  paper-equation crosscheck, all 306 coefficient comparisons and optimum tree
  witnesses, and exhaustive tiny-state checks.
- `<solver>/errors/`: transport, validation or build errors; these do not count as
  completed runs. A cloud error stops submission; inspect it and rerun to resume.
- `validation.json`: local exact checks, seeded compatibility, tiny sampler
  checks, Toshiba coefficient export/dry runs and mock response validation.

The installed environment is `.venv/`; `requirements.lock` permits recreation.
`validate.py` sends no cloud jobs and writes no production benchmark runs.

After changing any benchmark source or pinned package, `protocol.json` protects
against silently mixing different configurations. Review changes before creating
a new experiment directory.
