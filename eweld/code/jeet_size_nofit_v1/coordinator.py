"""CPU-only orchestration of fixed pointwise-prediction re-mixtures.

48 restartable partition/model/seed analysis units; no original source writes.
Completed units are committed after exact support and original-score checks.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import gzip
import io
import json
import math
from pathlib import Path
import platform
import sys
import time
import traceback
import uuid

from .common import (NofitError, atomic_bytes, atomic_json, file_identity, fingerprint,
                     json_ready, load_json, log, read_csv, require, safe_under,
                     sha256_file, timestamp, utc_now, write_csv)

MODELS = ('dlinear', 'nlinear', 'tide', 'tsmixer', 'itransformer', 'patchtst', 'nbeats', 'nhits')
SEEDS = (42, 123, 777)
PARTITIONS = ('K3', 'K5')
ORIGINAL_METHODS = ('global', 'full_ft_raw', 'full_ft_fixed', 'full_ft_hierarchical',
                    'l2sp_raw', 'l2sp_fixed', 'l2sp_hierarchical')
NS_RELATIVE = 'eweld/results/nofit_size_factor_v1'
VARIANT = 'size_factor_one'
UNIT_TABLES = ('customer_seed', 'customer_month_seed', 'official_reconstruction',
               'official_month_reconstruction')
FINAL_TABLES = {
    'summary': 'SIZE1_SUMMARY32.csv',
    'seed_summary': 'SIZE1_SEED_SUMMARY96.csv',
    'customer': 'CUSTOMER.csv.gz',
    'customer_seed': 'CUSTOMER_SEED.csv.gz',
    'cluster_summary': 'CLUSTER_SUMMARY128.csv',
    'month_summary': 'MONTH_SUMMARY384.csv',
    'customer_month': 'CUSTOMER_MONTH.csv.gz',
    'customer_month_seed': 'CUSTOMER_MONTH_SEED.csv.gz',
    'comparisons': 'CONTRASTS64.csv',
    'monthly_comparisons': 'MONTHLY_CONTRASTS768.csv',
    'severe_cases': 'SEVERE_CUSTOMERS.csv.gz',
    'monthly_severe_cases': 'MONTHLY_SEVERE_CASES.csv.gz',
    'seed_month_severe_cases': 'SEED_MONTH_SEVERE_CASES.csv.gz',
    'activation': 'ACTIVATION.csv',
}
EXPECTED_COUNTS = {'summary': 32, 'seed_summary': 96, 'customer': 4896,
                   'customer_seed': 14688, 'cluster_summary': 128,
                   'month_summary': 384, 'customer_month': 54432,
                   'customer_month_seed': 163296, 'comparisons': 64,
                   'monthly_comparisons': 768}


def write_records(path, records):
    payload = b''.join((json.dumps(json_ready(r), sort_keys=True, separators=(',', ':'),
                                  ensure_ascii=False, allow_nan=False)+'\n').encode('utf-8') for r in records)
    atomic_bytes(path, gzip.compress(payload, mtime=0))


def iter_records(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def code_manifest():
    base = Path(__file__).resolve().parent
    records = [file_identity(p, base) for p in sorted(base.glob('*.py'))]
    return {'schema': 'JEET_SIZE1_SOURCE_MANIFEST_V1', 'files': records,
            'source_fingerprint': fingerprint(records),
            'new_model_fit_calls': 0, 'new_model_forward_calls': 0,
            'gpu_process_observation_or_gate': False}


def runtime_check():
    import numpy as np
    import pandas as pd
    record = {'python': platform.python_version(), 'python_executable': sys.executable,
              'numpy': np.__version__, 'pandas': pd.__version__, 'platform': sys.platform,
              'gpu_probe_performed': False, 'model_framework_import_required': False}
    require(sys.version_info[:2] == (3, 10), 'Use the existing EWELD Python 3.10 environment; found ' + record['python'])
    require(np.__version__ == '1.26.4', 'Accepted numerical runtime requires numpy 1.26.4; found ' + np.__version__ + '. No environment was changed.')
    require(pd.__version__ == '2.2.3', 'Accepted numerical runtime requires pandas 2.2.3; found ' + pd.__version__ + '. No environment was changed.')
    return record


def numerical_probe():
    import numpy as np
    from . import source_statistics as s
    t = np.array([np.datetime64('2021-01-01', 'ns')]).astype(np.int64)
    y = np.zeros((1, 24), dtype=np.float64)
    g, a = np.full_like(y, 2.), np.full_like(y, 4.)
    p = s.blend_predictions(g, a, .25)
    require(np.array_equal(p, np.full_like(y, 2.5)), 'Fixed-source blend direction probe failed.')
    met = s.prediction_metrics(y, p)
    require(met['mae'] == 2.5 and met['smape'] == 200., 'Zero-target metric probe failed.')
    require(s.prediction_metrics(y, y)['smape'] == 0., 'sMAPE 0/0 policy probe failed.')
    h = s.hierarchical_components(.8, [1., 2., 3.], 66)
    require(abs(h['lambda_hierarchical'] - .25) < 1e-14, 'Original hierarchy probe failed.')
    size1 = min(1., max(0., round((.8 * h['f_seed'] * 1.0 * h['stability_factor']) / .05) * .05))
    require(abs(size1 - .55) < 1e-14, 'Size-only ablation probe failed.')
    digest = s.canonical_block('FIXTURE', t, y)[2]
    rejected = False
    try:
        s.require_aligned('FIXTURE', t, y, t, np.ones_like(y))
    except s.StatisticsError:
        rejected = True
    require(rejected, 'Equal-count changed-target rejection failed.')
    return {'status': 'PASS', 'scope': 'CPU small numerical fixtures only',
            'blend_direction': 'PASS', 'sMAPE_zero_policy': 'PASS',
            'original_hierarchy_and_single_size_removal': 'PASS',
            'same_count_target_mismatch_rejected': True, 'fixture_digest': digest,
            'production_prediction_arrays_consumed': False}


def prepare(root, authority_dir, runtime, *, context=None):
    from .inputs import inspect_sources, coefficient_records
    root, authority_dir = Path(root).resolve(), Path(authority_dir).resolve()
    context = context if context is not None else inspect_sources(root, authority_dir)
    coeffs = coefficient_records(context)
    manifest = code_manifest()
    stable = {'schema': 'JEET_SIZE1_IDENTITY_V1', 'analysis_variant': VARIANT,
              'source_identity_fingerprint': context['source_identity_fingerprint'],
              'source_fingerprint': manifest['source_fingerprint'],
              'coefficient_fingerprint': fingerprint(coeffs),
              'runtime': {k: runtime[k] for k in ('numpy', 'pandas')},
              'python_major_minor': list(sys.version_info[:2]),
              'partitions': list(PARTITIONS), 'models': list(MODELS), 'seeds': list(SEEDS)}
    identity = fingerprint(stable)
    namespace = safe_under(root, NS_RELATIVE)
    run = safe_under(namespace, 'runs/size1_' + identity[:24])
    run.mkdir(parents=True, exist_ok=True)
    contract_path = run / 'ANALYSIS_CONTRACT.json'
    if contract_path.exists():
        old = load_json(contract_path)
        require(old.get('analysis_fingerprint') == identity and old.get('identity') == stable,
                'Existing analysis contract differs; existing results were preserved.')
    else:
        contract = {'schema': 'JEET_EWELD_SIZE_FACTOR_NOFIT_CONTRACT_V1',
            'analysis_variant': VARIANT, 'analysis_fingerprint': identity,
            'created_at': utc_now(), 'identity': stable, 'actual_root_at_creation': str(root),
            'runtime_at_creation': runtime, 'source_runs': {k: {
                'run_relative_path': v['run_relative_path'], 'execution_fingerprint': v['execution_fingerprint'],
                'expected_customers': v['expected_customers'], 'membership': v['membership'],
                'expected_month_counts': v['expected_month_counts']}
                for k, v in context['partitions'].items()},
            'fixed_policy': {'original_fixed_lambda_reselected': False,
                'original_n0_preserved': 75, 'new_effective_size_factor': 1.0,
                'rounding': 'original Python nearest ties-to-even, step 0.05',
                'stability_floor': .10, 'all_other_factors_preserved': True,
                'blend': 'Global + lambda_size1 * (raw_local - Global)',
                'pointwise_predictions_fixed': True, 'new_training': 0, 'new_forward': 0,
                'target_support_reduced': False, 'prediction_clipping': False,
                'smape_epsilon_added': False, 'new_n0_or_hyperparameter_search': False,
                'new_CI_or_p_values': False, 'predictions_ensembled_before_metrics': False},
            'scientific_scope': 'Post-hoc single-component size-factor removal on already observed 2021 TEST; K3 primary and K5 sensitivity preserved.',
            'pure_K_causal_effect_or_n0_optimum_claim': False,
            'original_sources_are_read_only': True, 'expected_rows': EXPECTED_COUNTS,
            'expected_completed_units': 48,
            'official_reconstruction_tolerance': {'rtol': 1e-10, 'atol': 1e-10},
            'original_input_metadata': context['source_files']}
        atomic_json(contract_path, contract)
        atomic_json(run / 'SOURCE_MANIFEST.json', manifest)
        atomic_json(run / 'INPUT_IDENTITIES.json', {'source_files': context['source_files'],
                     'authority_files': context.get('authority_files', []),
                     'source_identity_fingerprint': context['source_identity_fingerprint']})
        write_csv(run / 'COEFFICIENTS128.csv', coeffs)
        atomic_json(run / 'RUN_STATUS.json', {'schema': 'JEET_SIZE1_RUN_STATUS_V1',
                    'status': 'READY_NOT_EVALUATED', 'analysis_fingerprint': identity,
                    'completed_units': 0, 'expected_units': 48, 'at': utc_now()})
    atomic_json(namespace / 'LATEST.json', {'run_relative_path': run.relative_to(root).as_posix(),
                'analysis_fingerprint': identity, 'at': utc_now()})
    return context, coeffs, run, identity


def check(root, authority_dir, runtime):
    started = time.perf_counter()
    context, coeffs, run, identity = prepare(root, authority_dir, runtime)
    probe = numerical_probe()
    changed = {part: sum(bool(r.get('lambda_changed',
                         not math.isclose(float(r['lambda_size1']), float(r['lambda_hierarchical']), abs_tol=1e-12, rel_tol=0)))
                         for r in coeffs if r['partition'] == part) for part in PARTITIONS}
    report = {'schema': 'JEET_SIZE1_CHECK_V1', 'status': 'PASS', 'at': utc_now(),
              'analysis_fingerprint': identity, 'coefficient_cells': len(coeffs),
              'changed_coefficient_cells': changed, 'numerical_probe': probe,
              'pointwise_array_hashes_fully_checked': False,
              'pointwise_array_hash_policy': 'Validate each consumed array and exact keys/targets during Run/Resume; a metadata check alone is not completion.',
              'production_analysis_executed': False, 'runtime': runtime,
              'wall_seconds': time.perf_counter() - started}
    atomic_json(run / 'CHECK_REPORT.json', report)
    log('CHECK PASS | 128 coefficients verified | source predictions remain read-only | ' + str(run))
    return run, report


def _close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-10)


def _unit_id(partition, model, seed):
    return partition + '_' + model + '_seed' + str(seed)


def _unit_dir(run, partition, model, seed):
    return safe_under(run, 'units/' + _unit_id(partition, model, seed))


def validate_official_unit(context, partition, model, seed, reconstructed):
    path = Path(context['partitions'][partition]['run_dir']) / 'evaluation' / 'CUSTOMER_SEED.csv'
    require(path.is_file(), 'Official CUSTOMER_SEED.csv is required to reconstruct accepted scores: ' + str(path))
    expected = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for r in csv.DictReader(stream):
            if r['model'] == model and int(r['seed']) == seed and r['method'] in ORIGINAL_METHODS:
                key = (r['customer'], r['method'])
                require(key not in expected, 'Duplicate official customer-seed row: ' + str(key))
                expected[key] = r
    require(len(expected) == len(context['partitions'][partition]['expected_customers']) * 7,
            'Official original-support customer/seed reference is incomplete.')
    max_diff = defaultdict(float)
    require(len(reconstructed) == len(expected), 'Official reconstruction row count mismatch.')
    seen = set()
    for r in reconstructed:
        key = (r['customer'], r['method'])
        require(key in expected and key not in seen, 'Unexpected/duplicate official reconstruction key: ' + str(key))
        seen.add(key)
        old = expected[key]
        require(r['key_target_digest'] == old['key_target_digest'] and int(r['target_count']) == int(old['target_count'])
                and int(r['origin_count']) == int(old['origin_count']), 'Official reconstruction support differs: ' + str(key))
        for field in ('mae', 'rmse', 'smape', 'absolute_error_sum', 'squared_error_sum', 'smape_sum'):
            require(_close(r[field], old[field]), 'Official reconstruction mismatch ' + field + ': ' + str(key) +
                    ' new=' + str(r[field]) + ' official=' + str(old[field]))
            max_diff[field] = max(max_diff[field], abs(float(r[field]) - float(old[field])))
    return {'status': 'PASS', 'rows': len(reconstructed), 'maximum_absolute_difference': dict(max_diff),
            'reference': file_identity(path, Path(context['root'])),
            'scope': 'Accepted Global/raw/fixed/official-H annual customer-seed metrics reconstructed from the same pointwise arrays.'}


def _verify_unit(run, unit_dir, identity, root, hash_cache=None):
    current = unit_dir / 'CURRENT.json'
    if not current.is_file():
        return None
    pointer = load_json(current)
    attempt = safe_under(unit_dir, pointer['attempt_relative_path'])
    mf = attempt / 'UNIT_MANIFEST.json'
    require(mf.is_file() and sha256_file(mf) == pointer.get('manifest_sha256'), 'Completed unit manifest changed: ' + str(unit_dir))
    manifest = load_json(mf)
    require(manifest.get('status') == 'COMPLETE' and manifest.get('analysis_fingerprint') == identity,
            'Unit belongs to another or incomplete analysis: ' + str(unit_dir))
    for record in manifest['files']:
        p = safe_under(attempt, record['path'])
        require(p.is_file() and p.stat().st_size == record['bytes'] and sha256_file(p) == record['sha256'],
                'Completed unit output is missing/corrupt; prior attempt retained: ' + str(p))
    if hash_cache is not None:
        for r in manifest['consumed_prediction_files']:
            rel = r['relative_path']
            p = safe_under(root, rel)
            require(p.is_file() and p.stat().st_size == r['bytes'], 'Frozen prediction input missing/size-changed: ' + str(p))
            if rel not in hash_cache:
                hash_cache[rel] = sha256_file(p)
            require(hash_cache[rel] == r['sha256'], 'Frozen prediction bytes changed; existing analysis not reused: ' + str(p))
    return attempt, manifest


def _process_unit(context, coefficients, run, identity, partition, model, seed):
    from .inputs import iter_blocks
    from .compute import score_block
    started = time.perf_counter()
    unit = _unit_dir(run, partition, model, seed)
    attempt = unit / 'attempts' / (timestamp() + '_' + uuid.uuid4().hex[:8])
    attempt.mkdir(parents=True, exist_ok=False)
    request = {'partition': partition, 'model': model, 'seed': seed,
               'analysis_fingerprint': identity, 'analysis_variant': VARIANT,
               'at': utc_now(), 'new_training': 0, 'new_forward': 0}
    atomic_json(attempt / 'REQUEST.json', request)
    tables = {key: [] for key in UNIT_TABLES}
    evidence = []
    try:
        for count, block in enumerate(iter_blocks(context, partition, model, seed), 1):
            uid, cluster, origins, y, global_prediction, full_ft, l2sp, item = block
            scored = score_block(partition, model, seed, uid, cluster, origins, y,
                                 global_prediction, full_ft, l2sp, coefficients)
            for key in UNIT_TABLES:
                tables[key].extend(scored[key])
            evidence.append(item)
            if count == 1 or count % 20 == 0 or count == len(context['partitions'][partition]['expected_customers']):
                log('MIX ' + _unit_id(partition, model, seed) + ' customers=' + str(count) + '/' +
                    str(len(context['partitions'][partition]['expected_customers'])) +
                    ' elapsed=' + format(time.perf_counter() - started, '.1f') + 's')
        expected = len(context['partitions'][partition]['expected_customers'])
        require(len(evidence) == expected and len(tables['customer_seed']) == 2 * expected,
                'Full original customer support was not consumed; no reduced-support result is accepted.')
        reconciliation = validate_official_unit(context, partition, model, seed, tables['official_reconstruction'])
        atomic_json(attempt / 'OFFICIAL_RECONSTRUCTION_AUDIT.json', reconciliation)
        for key in UNIT_TABLES:
            write_records(attempt / (key + '.jsonl.gz'), tables[key])
        write_records(attempt / 'INPUT_READ_EVIDENCE.jsonl.gz', evidence)
        consumed = {}
        for item in evidence:
            for f in item['files']:
                if f['relative_path'] in consumed:
                    require(consumed[f['relative_path']]['sha256'] == f['sha256'], 'Input identity changed within unit.')
                consumed[f['relative_path']] = f
        manifest = {**request, 'schema': 'JEET_SIZE1_COMMITTED_UNIT_V1', 'status': 'COMPLETE',
                    'customers': expected, 'record_counts': {k: len(v) for k, v in tables.items()},
                    'official_reconstruction': reconciliation, 'consumed_prediction_files': list(consumed.values()),
                    'wall_seconds': time.perf_counter() - started,
                    'files': [file_identity(p, attempt) for p in sorted(attempt.iterdir()) if p.is_file()]}
        atomic_json(attempt / 'UNIT_MANIFEST.json', manifest)
        atomic_json(unit / 'CURRENT.json', {'status': 'COMPLETE',
                    'attempt_relative_path': attempt.relative_to(unit).as_posix(),
                    'manifest_sha256': sha256_file(attempt / 'UNIT_MANIFEST.json'), 'at': utc_now()})
        log('UNIT COMPLETE ' + _unit_id(partition, model, seed) + ' original-score reconciliation PASS')
        return attempt, manifest
    except BaseException as exc:
        # Partial rows stay diagnostic only; CURRENT is never committed here.
        for key in UNIT_TABLES:
            if tables[key]:
                write_records(attempt / ('partial_' + key + '.jsonl.gz'), tables[key])
        if evidence:
            write_records(attempt / 'partial_INPUT_READ_EVIDENCE.jsonl.gz', evidence)
        atomic_json(attempt / 'FAILURE.json', {**request, 'status': 'FAILED',
                    'error_type': type(exc).__name__, 'error': str(exc),
                    'traceback': traceback.format_exc(), 'completed_customer_blocks': len(evidence),
                    'wall_seconds': time.perf_counter() - started,
                    'partial_rows_not_used_as_complete_results': True})
        raise


def _normalise_csv_number(value):
    return None if value in (None, '') else float(value)


def _compare_summary_records(generated, original_rows, model, *, by_period=False, by_cluster=False):
    fields = ('mean_customer_mae', 'mean_customer_rmse', 'mean_customer_smape',
              'negative_transfer_rate', 'severe_negative_transfer_rate', 'mean_gain_pct')
    def key(r):
        return (r['method'], str(r.get('period', 'ALL')) if by_period else 'ALL',
                str(r.get('cluster', '')) if by_cluster else '')
    def index(rows, label):
        result = {}
        for row in rows:
            if row['model'] != model or row['method'] not in ORIGINAL_METHODS:
                continue
            cell = key(row)
            require(cell not in result, 'Duplicate ' + label + ' official summary key: ' + str(cell))
            result[cell] = row
        return result
    expected = index(original_rows, 'accepted')
    actual = index(generated, 'reconstructed')
    require(set(expected) == set(actual), 'Reconstructed official summary matrix differs from the accepted matrix.')
    maximum = 0.0
    for k, r in actual.items():
        old = expected[k]
        require(r['status'] == 'COMPLETE' and old['status'] == 'COMPLETE', 'Original summary reconstruction is incomplete.')
        require(int(r['expected_customers']) == int(old['expected_customers']) and
                int(r['complete_customers']) == int(old['complete_customers']), 'Original summary denominator differs.')
        for f in fields:
            a, b = _normalise_csv_number(r.get(f)), _normalise_csv_number(old.get(f))
            require((a is None and b is None) or (a is not None and b is not None and _close(a, b)),
                    'Original summary arithmetic mismatch ' + str(k) + ' field=' + f)
            if a is not None:
                maximum = max(maximum, abs(a-b))
        for f in ('negative_transfer_count', 'severe_negative_transfer_count', 'gain_defined_customers'):
            require(int(r[f]) == int(old[f]), 'Original summary risk-count mismatch: ' + str(k) + ' ' + f)
    return {'status': 'PASS', 'rows': len(actual), 'maximum_absolute_difference': maximum}


def validate_official_group(context, partition, model, annual, monthly):
    from . import source_statistics as s
    part = context['partitions'][partition]
    reconstructed = s.summarize(annual, part['expected_customer_clusters'], models=(model,),
                                month_rows=monthly, expected_month_customers=part['expected_month_customers'])
    official = part['official']
    # Scratch is intentionally absent: no scratch predictions are needed for a
    # fixed FT/L2 component ablation. All seven relevant paths are checked.
    overall = _compare_summary_records(reconstructed['summary'], read_csv(official['SUMMARY_64']), model)
    months = _compare_summary_records(reconstructed['month_summary'], read_csv(official['MONTH_SUMMARY']), model, by_period=True)
    clusters = _compare_summary_records(reconstructed['cluster_summary'], read_csv(official['CLUSTER_SUMMARY']), model, by_cluster=True)
    return {'partition': partition, 'model': model, 'status': 'PASS',
            'overall': overall, 'monthly': months, 'clusters': clusters,
            'customer_month_seed_input_file_required': False,
            'full_original_array_predictions_unchanged': True}


class TableSpool:
    """Two-pass JSON spool keeps memory bounded and columns stable on failures."""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.fields = defaultdict(dict)
        self.counts = defaultdict(int)

    def add(self, name, rows):
        with (self.directory / (name + '.jsonl')).open('a', encoding='utf-8', newline='\n') as stream:
            for row in rows:
                for field in row:
                    self.fields[name].setdefault(field, None)
                stream.write(json.dumps(json_ready(row), ensure_ascii=False, separators=(',', ':'), allow_nan=False)+'\n')
                self.counts[name] += 1

    def finish(self, destination):
        destination = Path(destination)
        outputs = []
        for key, name in FINAL_TABLES.items():
            path = destination / name
            fields = list(self.fields[key]) or ['status']
            opener = gzip.open if name.endswith('.gz') else open
            with opener(path, 'wt', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
                writer.writeheader()
                source = self.directory / (key + '.jsonl')
                if source.is_file():
                    with source.open(encoding='utf-8') as incoming:
                        for line in incoming:
                            row = json.loads(line)
                            writer.writerow({k: json.dumps(v, ensure_ascii=False, separators=(',', ':'))
                                             if isinstance(v, (dict, list)) else v for k, v in row.items()})
            outputs.append({'table': key, 'row_count': self.counts[key], **file_identity(path, destination)})
        # Spools only mirror committed JSON inputs and are not the audit record.
        for f in self.directory.iterdir():
            f.unlink()
        self.directory.rmdir()
        return outputs


def aggregate(context, run, identity, accepted_units, invocation_id):
    from .compute import aggregate_records
    started = time.perf_counter()
    directory = run / 'evaluations' / invocation_id
    directory.mkdir(parents=True, exist_ok=False)
    spool = TableSpool(directory / '_spool')
    reconstructions = []
    failures = []
    group_completion = []
    statuses = Counter()
    for partition in PARTITIONS:
        part = context['partitions'][partition]
        for model in MODELS:
            records = {key: [] for key in UNIT_TABLES}
            for seed in SEEDS:
                accepted = accepted_units.get(_unit_id(partition, model, seed))
                if accepted:
                    attempt, _ = accepted
                    for key in UNIT_TABLES:
                        records[key].extend(iter_records(attempt / (key + '.jsonl.gz')))
            group_complete = all(_unit_id(partition, model, s) in accepted_units for s in SEEDS)
            if group_complete:
                try:
                    review = validate_official_group(context, partition, model,
                                records['official_reconstruction'], records['official_month_reconstruction'])
                    reconstructions.append(review)
                except Exception as exc:
                    failures.append({'partition': partition, 'model': model, 'error': str(exc),
                                     'phase': 'official_annual_cluster_month_reconstruction'})
                    # A group whose original scores cannot be recovered does
                    # not provide an accepted new result, even if units exist.
                    records['customer_seed'] = []
                    records['customer_month_seed'] = []
            tables = aggregate_records(records['customer_seed'], records['customer_month_seed'],
                       {partition: part['expected_customer_clusters']},
                       {partition: part['expected_month_customers']}, models=(model,))
            group_completion.append({'partition': partition, 'model': model,
                                     'status': tables['metadata']['status'],
                                     'all_required_summaries_complete': tables['metadata']['all_required_summaries_complete']})
            for key in FINAL_TABLES:
                spool.add(key, tables[key])
            statuses.update(row['status'] for row in tables['summary'])
            log('AGGREGATE ' + partition + ' ' + model + ' | ' +
                ','.join(row['status'] for row in tables['summary']))
    outputs = spool.finish(directory)
    counts = dict(spool.counts)
    complete = (len(accepted_units) == 48 and statuses == {'COMPLETE': 32} and not failures
                and len(group_completion) == 16
                and all(r['all_required_summaries_complete'] for r in group_completion))
    if complete:
        for key, expected in EXPECTED_COUNTS.items():
            require(counts.get(key) == expected, 'Required final table size differs: ' + key +
                    ' actual=' + str(counts.get(key)) + ' expected=' + str(expected))
        require(len(reconstructions) == 16, 'Missing official score reconciliation group.')
    support = {'schema': 'JEET_SIZE1_SUPPORT_AUDIT_V1',
            'status': 'PASS' if complete else 'INCOMPLETE',
            'original_customers': 153, 'declared_seeds': list(SEEDS),
            'actual_expected_customers_by_partition': {k: len(v['expected_customers']) for k,v in context['partitions'].items()},
            'monthly_counts': {k: v['expected_month_counts'] for k,v in context['partitions'].items()},
            'same_count_only_check': False,
            'exact_time_and_target_digest_checked': len(accepted_units) == 48,
            'original_keys_targets_and_dtypes_checked_in_consumption_evidence': len(accepted_units) == 48,
            'committed_unit_support_checks_passed': bool(accepted_units),
            'committed_units_with_full_support_checked': len(accepted_units),
            'expected_units_with_full_support': 48,
            'support_check_scope_on_partial': 'Only committed units are verified; failed or absent units are not represented as checked.',
            'support_reduced': False, 'prediction_clipping': False, 'zero_targets_removed': False,
            'official_reconstruction_groups': reconstructions, 'failures': failures}
    atomic_json(directory / 'SUPPORT_AUDIT.json', support)
    report = {'schema': 'JEET_SIZE1_EVALUATION_V1', 'status': 'COMPLETE' if complete else 'INCOMPLETE',
              'analysis_fingerprint': identity, 'analysis_variant': VARIANT,
              'at': utc_now(), 'completed_units': len(accepted_units), 'expected_units': 48,
              'summary_status_counts': dict(statuses), 'actual_rows': counts,
              'expected_rows': EXPECTED_COUNTS, 'tables': outputs,
              'group_completion': group_completion,
              'original_score_reconstruction_status': 'PASS' if len(reconstructions) == 16 and not failures else 'INCOMPLETE',
              'failures': failures, 'new_training_calls': 0, 'new_forward_calls': 0,
              'new_CI_or_p_values': False, 'wall_seconds': time.perf_counter() - started}
    atomic_json(directory / 'EVALUATION.json', report)
    atomic_json(directory / 'MANIFEST.json', {'files': [file_identity(p, directory)
                for p in sorted(directory.iterdir()) if p.is_file()]})
    atomic_json(run / 'EVALUATION_CURRENT.json', {'relative_path': directory.relative_to(run).as_posix(),
                'manifest_sha256': sha256_file(directory / 'MANIFEST.json'),
                'status': report['status'], 'at': utc_now()})
    return directory, report


def execute(root, authority_dir, runtime, action='Run', *, context=None):
    started = time.perf_counter()
    context, coefficients, run, identity = prepare(root, authority_dir, runtime, context=context)
    numerical_probe()
    invocation = timestamp() + '_' + uuid.uuid4().hex[:8]
    invocation_dir = run / 'invocations' / invocation
    invocation_dir.mkdir(parents=True, exist_ok=False)
    atomic_json(invocation_dir / 'REQUEST.json', {'action': action, 'at': utc_now(),
                'runtime': runtime, 'analysis_fingerprint': identity})
    atomic_json(run / 'RUN_STATUS.json', {'status': 'RUNNING', 'analysis_fingerprint': identity,
                'invocation': invocation, 'at': utc_now()})
    accepted = {}
    failures = []
    reused = 0
    computed = 0
    hashes = {}
    for partition in PARTITIONS:
        for model in MODELS:
            for seed in SEEDS:
                key = _unit_id(partition, model, seed)
                unit = _unit_dir(run, partition, model, seed)
                try:
                    prior = _verify_unit(run, unit, identity, Path(root), hashes)
                    if prior is not None:
                        accepted[key] = prior
                        reused += 1
                        log('REUSED VERIFIED ' + key)
                    else:
                        accepted[key] = _process_unit(context, coefficients, run, identity, partition, model, seed)
                        computed += 1
                except Exception as exc:
                    failures.append({'unit_id': key, 'phase': 'unit', 'error_type': type(exc).__name__,
                                     'error': str(exc), 'traceback': traceback.format_exc(), 'at': utc_now()})
                    log('UNIT FAILED ' + key + ' | ' + str(exc))
                    atomic_json(invocation_dir / 'FAILURES.json', failures)
    directory, evaluation = aggregate(context, run, identity, accepted, invocation)
    failures.extend(evaluation['failures'])
    status = 'COMPLETE' if evaluation['status'] == 'COMPLETE' and not failures else 'PARTIAL'
    # Hash only metadata and consumed inputs, not the unrelated original raw
    # preparation/checkpoint set. No original 889-cache audit is repeated.
    frozen_inputs = []
    for r in context['source_files']:
        path = safe_under(root, r['relative_path'])
        require(path.stat().st_size == r['bytes'] and sha256_file(path) == r['sha256'],
                'Source metadata changed while this analysis was running: ' + str(path))
        frozen_inputs.append(r['relative_path'])
    audit = {'schema': 'JEET_SIZE1_EXECUTION_AUDIT_V1', 'status': 'PASS' if status == 'COMPLETE' else 'INCOMPLETE',
             'analysis_fingerprint': identity, 'at': utc_now(),
             'completed_units': len(accepted), 'reused_units_this_call': reused,
             'computed_units_this_call': computed, 'new_training': 0, 'new_forward': 0,
             'original_metadata_unchanged': True, 'metadata_files_checked_after': len(frozen_inputs),
             'all_128_original_coefficients_reconstructed': True,
             'single_size_component_only': True, 'original_annual_cluster_month_scores_reconstructed':
             evaluation['original_score_reconstruction_status'],
             'actual_table_counts': evaluation['actual_rows'], 'failures': failures,
             'scope': 'Exact saved input identities and recorded score reproduction, not new model validation or a new holdout.',
             'gpu_process_check': False, 'exclusive_gpu_benchmark_claim': False}
    atomic_json(invocation_dir / 'EXECUTION_AUDIT.json', audit)
    final = {'schema': 'JEET_SIZE1_RUN_STATUS_V1', 'status': status,
             'analysis_fingerprint': identity, 'analysis_variant': VARIANT,
             'invocation': invocation, 'at': utc_now(),
             'completed_units': len(accepted), 'expected_units': 48,
             'reused_units_this_call': reused, 'computed_units_this_call': computed,
             'new_training_calls': 0, 'new_forward_calls': 0,
             'evaluation_relative_path': directory.relative_to(run).as_posix(),
             'audit_relative_path': (invocation_dir / 'EXECUTION_AUDIT.json').relative_to(run).as_posix(),
             'wall_seconds_this_call': time.perf_counter() - started,
             'cost_scope': 'CPU I/O, saved prediction mixing, metrics, audits; not zero-cost computation.',
             'failure_count_this_call': len(failures)}
    atomic_json(invocation_dir / 'FINISH.json', final)
    atomic_json(run / 'RUN_STATUS.json', final)
    return run, final
