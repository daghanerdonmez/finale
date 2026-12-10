"""Check completeness, reported metrics, and reproducibility of the study."""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

from .run_clear_comparison import OUT, FAMILIES, MODELS, read_rows


def trace(row):
    return [(r['seed'], r['feasible'], r['cost'], r['energy']) for r in row['reads']]


def main():
    expected = dict(main=810, variants=216, controls=72, neal=36,
                    size=204, steinlib=12, runtime=54, time=90)
    data = {stage: read_rows(stage) for stage in expected}
    checks = Counter()
    total_reads = 0
    for stage, rows in data.items():
        assert len(rows) == expected[stage], (stage, len(rows))
        if stage == 'size':
            assert len({r['id'] for r in rows}) == len(rows)
            for r in rows:
                for field in ('variables', 'couplings'):
                    assert r['chordal_' + field] <= r['fowler_' + field]
                    if r['family'] == 'complete':
                        assert r['chordal_' + field] == r['fowler_' + field]
            continue
        assert len({(r['id'], r['model'], r['repeat'], r['solver']) for r in rows}) == len(rows)
        for row in rows:
            assert row['sweeps'] == 5000
            assert row['variable_order'] == 'common canonical semantic order'
            assert row['reference']['certified']
            assert row['reference']['optimum'] == row['optimum'] > 0
            assert row['max_energy_error'] < 1e-6
            reads = row['reads']
            total_reads += len(reads)
            assert len({r['seed'] for r in reads}) == len(reads)
            if stage != 'time':
                assert len(reads) == row['requested_reads'] == 100
                assert all(r['within_budget'] for r in reads)
            else:
                assert row['time_budget'] == 2
                assert all(r['within_budget'] == (r['completed_at'] <= 2) for r in reads)
                assert row['batch_seconds'] >= 2
            if stage in ('time', 'runtime'):
                assert row['timing_mode'] == 'serial'
            eligible = [r for r in reads if r['within_budget']]
            valid = [r for r in eligible if r['feasible']]
            assert row['eligible_reads'] == len(eligible)
            assert row['feasible_reads'] == len(valid)
            assert all(r['cost'] >= row['optimum'] for r in valid)
            assert row['optimal_reads'] == sum(r['cost'] == row['optimum'] for r in valid)
            assert row['optimum_found'] == (row['optimal_reads'] > 0)
            best = min((r['cost'] for r in valid), default=None)
            assert row['best_feasible_cost'] == best
            if best is None:
                assert row['best_gap_percent'] is None
            else:
                assert math.isclose(row['best_gap_percent'], 100 * (best / row['optimum'] - 1), abs_tol=1e-8)
            assert all(r['energy'] >= r['cost'] - 1e-6 for r in reads)
            assert all(r['feasible'] for r in reads if abs(r['energy'] - r['cost']) < 1e-6)
            checks['metric_checks'] += 1
    main_rows = data['main']
    assert len({r['id'] for r in main_rows}) == 135
    cells = Counter((r['family'], r['requested_n'], r['model']) for r in main_rows)
    assert len(cells) == len(FAMILIES) * 3 * 2 and set(cells.values()) == {15}
    main_lookup = {(r['id'], r['model'], r['repeat']): r for r in main_rows}
    for row in data['runtime']:
        other = main_lookup[row['id'], row['model'], 0]
        assert trace(row) == trace(other), (row['id'], row['model'])
        checks['serial_reproduction_batches'] += 1
    for row in data['variants']:
        key = row['id'], row['model'], 0
        if key in main_lookup:
            assert trace(row) == trace(main_lookup[key])
            checks['secondary_baseline_reproduction_batches'] += 1
    controls = defaultdict(dict)
    for row in data['controls']:
        if row['family'] == 'complete':
            controls[row['id']][row['model']] = row
    assert len(controls) == 6
    for case_id, pair in controls.items():
        assert set(pair) == set(MODELS)
        assert trace(pair['fowler']) == trace(pair['chordal']), case_id
        assert pair['fowler']['beta_range'] == pair['chordal']['beta_range']
        checks['identical_complete_control_pairs'] += 1
    previous = Path('output/chordal_experiments_2026-10-17')
    hashes = json.loads((previous / 'source_hashes.json').read_text())
    for source in ('SteinerTreeProblemQUBO/research/steiner_to_bqm_chordal.py',
                   'SteinerTreeProblemQUBO/AlexFowler/steiner_to_bqm_alex.py'):
        assert hashlib.sha256(Path(source).read_bytes()).hexdigest() == hashes[source]
        checks['unchanged_core_models'] += 1
    correctness = [json.loads(s) for s in (previous / 'correctness.jsonl').read_text().splitlines()]
    assert len(correctness) == 48
    for model in MODELS:
        assert all(r['models'][model]['status'] == 2 and r['models'][model]['proven_match']
                   and r['models'][model]['cost'] == r['optimum'] for r in correctness)
    protocol = json.loads((OUT / 'protocol.json').read_text())
    for source, digest in protocol['source_hashes'].items():
        assert hashlib.sha256(Path(source).read_bytes()).hexdigest() == digest, source
        checks['protocol_source_hash_matches'] += 1
    analysis_sources = [Path(__file__), Path(__file__).with_name('plot_clear_comparison.py')]
    result = dict(passed=True, record_counts={s: len(r) for s, r in data.items()},
                  total_sampled_reads=total_reads,
                  maximum_reported_energy_error=max(r['max_energy_error'] for s, rows in data.items()
                                                    if s != 'size' for r in rows),
                  previous_exact_correctness={m: '48/48' for m in MODELS}, checks=dict(checks),
                  analysis_source_hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                          for p in analysis_sources})
    (OUT / 'audit.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
