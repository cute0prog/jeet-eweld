"""Exact K3/K5 TEST support proof and descriptive paired comparisons.

This module does not fit or predict. Raw TEST arrays are consumed only by the
explicit post-freeze support check. Missing K5 rows stay on the original153
customer denominator; no available-only primary score, CI or p-value is emitted.
"""
from __future__ import annotations

import math
from pathlib import Path
import time

import numpy as np

from .common import (MODELS, OUTPUTS, SEEDS, config_dir, dump_json, elapsed,
                     file_identity, fingerprint, load_json, read_csv, require,
                     safe_relative, sha256_file, utc_now, write_csv)
from .predictions import load_prediction
from .statistics import canonical_block

ACCEPTED_K3 = '826ed2c65a037a1f92bd70211f02b73f17e9a20931861410b53132cb3414fd94'
SUPPORT_AUDIT_NAME = 'K3_K5_TEST_SUPPORT_AUDIT.json'
GOOD_CUSTOMER = {'COMPLETE', 'COMPLETE_WITH_STRUCTURAL_FALLBACK'}
GOOD_SEED = {'COMPLETE', 'REUSED_VERIFIED', 'IMPORTED_VERIFIED', 'STRUCTURAL_GLOBAL_FALLBACK'}
METRICS = ('mae', 'rmse', 'smape')


def _true(value):
    return value is True or str(value).lower() == 'true'


def _finite(value):
    if isinstance(value, bool) or value in (None, ''):
        return None
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _baseline(root, k3_run_dir=None):
    root = Path(root)
    reference = load_json(config_dir(root) / 'K3_BASELINE_REFERENCE.json')
    directory = (Path(k3_run_dir) if k3_run_dir is not None else
                 safe_relative(root, reference['run_relative_path']))
    contract_path = directory / 'EXECUTION_CONTRACT.json'
    expected_contract = reference.get('expected_contract_sha256', reference.get('contract_sha256'))
    require(bool(expected_contract) and sha256_file(contract_path) == expected_contract,
            'Accepted K3 execution contract bytes differ')
    contract = load_json(contract_path)
    expected_fingerprint = reference.get('execution_fingerprint', reference.get('fingerprint', ACCEPTED_K3))
    require(expected_fingerprint == ACCEPTED_K3 and contract.get('execution_fingerprint') == ACCEPTED_K3,
            'Paired comparison requires the accepted K3 execution identity')
    audit_path = directory / 'EXECUTION_AUDIT.json'
    audit = load_json(audit_path)
    expected_audit = reference.get('expected_audit_sha256')
    if expected_audit:
        require(sha256_file(audit_path) == expected_audit, 'Accepted K3 execution audit bytes differ')
    require(audit.get('status') == 'PASS' and audit.get('execution_fingerprint') == ACCEPTED_K3,
            'Accepted K3 execution audit is absent or incomplete')
    metrics = load_json(directory / 'evaluation/METRICS.json')
    require(metrics.get('status') == 'COMPLETE' and metrics.get('primary_complete') is True and
            metrics.get('expected_seeds') == list(SEEDS) and not metrics.get('technical_only'),
            'Accepted K3 primary three-seed evaluation is incomplete')
    calculated = fingerprint({key: metrics[key] for key in (
        'summary', 'expected_seeds', 'calibration_fingerprint', 'original_key_digest', 'files')})
    require(calculated == metrics.get('evaluation_fingerprint') == audit.get('evaluation_fingerprint'),
            'Accepted K3 evaluation fingerprint differs')
    paths = {}
    for name in ('SUPPORT.json', 'CUSTOMER.csv', 'CUSTOMER_SEED.csv', 'SEED_SUMMARY.csv'):
        recorded = metrics.get('files', {}).get(name) or {}
        path = directory / 'evaluation' / name
        identity = file_identity(path)
        require(identity == {key: recorded.get(key) for key in ('sha256', 'bytes')},
                'Accepted K3 evaluation file differs: ' + name)
        paths[name] = {**identity, 'relative_path': 'evaluation/' + name}
    support = load_json(directory / 'evaluation/SUPPORT.json')
    require(support.get('scoreable_role_customer_n') == 153 and support.get('expected_seeds') == list(SEEDS) and
            support.get('role') == 'test' and support.get('unit') == 'kWh' and not support.get('technical_only'),
            'Accepted K3 TEST support contract differs')
    return directory, contract, metrics, support, paths


def verify_k3_test_support(root, run_dir, prepared_test, *, k3_run_dir=None):
    """Before scoring, compare actual K3 NPZ keys/targets with the K5 TEST bank.

    Count matching is insufficient: load_prediction rehashes every source NPZ,
    checks its generation identity and compares ordered origins and target arrays.
    Failures are written before raising; no customer is removed.
    """
    started = time.monotonic()
    run_dir = Path(run_dir)
    report = {'schema': 'JEET_EWELD_K3_K5_TEST_SUPPORT_AUDIT_V1', 'status': 'FAILED',
              'role': 'test', 'expected_customers': 153, 'source_execution_fingerprint': ACCEPTED_K3,
              'actual_npz_bytes_rehashed': True, 'actual_origins_and_targets_compared': True,
              'support_intersection_or_customer_removal': False, 'verified_customers': 0,
              'training_or_prediction_performed': False, 'at': utc_now()}
    rows = []
    try:
        require(getattr(prepared_test, 'allow_test', False), 'TEST support check needs an explicitly released TEST reader')
        contract = load_json(run_dir / 'EXECUTION_CONTRACT.json')
        require(contract.get('status') == 'FROZEN_BEFORE_TEST' and
                contract.get('created_before_this_run_test_values_opened') is True,
                'K5 contract must be frozen before TEST support inspection')
        gate = load_json(run_dir / 'TEST_RELEASE_GATE.json')
        require(bool(gate.get('eligible_models')), 'No model has passed the fixed K5 TEST release gate')
        calibration_path = run_dir / 'calibration/CALIBRATION.json'
        require(gate.get('calibration_sha256') == sha256_file(calibration_path),
                'DEV coefficients changed after the TEST release gate')
        source, source_contract, metrics, support, identities = _baseline(root, k3_run_dir)
        require(list(source_contract.get('ordered_ids', [])) == list(prepared_test.ids),
                'K3/K5 ordered156 cohort differs')
        bank = prepared_test.bank(prepared_test.ids, 'test')
        original = {uid: bank.customer(uid) for uid in prepared_test.ids}
        ids = [uid for uid in prepared_test.ids if len(original[uid]['origins_ns'])]
        expected = support['expected_customer_clusters']
        require(len(ids) == 153 and set(ids) == set(expected), 'K3/K5 exact153 customer support differs')
        require(bank.keys_digest == support['original_key_digest'], 'K3/K5 original ordered key digest differs')
        jobdir = source / 'jobs/dlinear_seed42_global_all'
        spec = load_json(jobdir / 'FORECAST_JOB.json')
        summary = load_json(jobdir / 'training_summary.json')
        directory = jobdir / 'predictions/test'
        manifest = load_json(directory / 'PREDICTION_BANK.json')
        require((spec.get('model'), spec.get('seed'), spec.get('method'), spec.get('cluster')) ==
                ('dlinear', 42, 'global', None), 'K3 reference Global generation coordinates differ')
        require(spec.get('technical_only') is False and summary.get('technical_only') is False,
                'Technical Global cannot establish production TEST support')
        require(spec.get('ids') == list(prepared_test.ids) and manifest.get('ordered_ids') == list(prepared_test.ids),
                'K3 Global channel order differs')
        require(summary.get('status') == 'COMPLETE' and summary.get('fingerprint') == spec.get('fingerprint') ==
                manifest.get('job_fingerprint') and summary.get('best_state_sha256') == manifest.get('best_state_sha256'),
                'K3 reference Global generation/best-state identity differs')
        require(manifest.get('status') == 'COMPLETE' and manifest.get('role') == 'test' and
                manifest.get('unit') == 'kWh' and manifest.get('technical_only') is False and
                set(manifest.get('files', {})) == set(ids), 'K3 Global TEST reference bank support/role differs')
        digests = {}
        for uid in ids:
            value = original[uid]
            digest = canonical_block(uid, value['origins_ns'], value['y'])[2]
            require(digest == support['customer_key_target_digests'][uid],
                    'K3 accepted metric keys/targets differ from new K5 input: ' + uid)
            load_prediction(directory, uid, value['origins_ns'], value['y'],
                            expected_job_fingerprint=spec['fingerprint'])
            digests[uid] = digest
            rows.append({'customer': uid, 'status': 'PASS', 'k3_cluster': int(expected[uid]),
                         'k5_cluster': int(prepared_test.clusters[uid]),
                         'origins': len(value['origins_ns']), 'target_count': int(value['y'].size),
                         'key_target_digest': digest, 'k3_npz_sha256': manifest['files'][uid]['sha256'],
                         'exact_origins_equal': True, 'exact_targets_equal': True})
        report.update(status='PASS', verified_customers=len(rows), ordered_test_customers=ids,
                      consumer_execution_fingerprint=contract.get('execution_fingerprint'),
                      k5_role_bank_input_digest=bank.digest, original_key_digest=bank.keys_digest,
                      customer_key_target_digests=digests,
                      target_counts={r['customer']: r['target_count'] for r in rows},
                      k5_customer_clusters={uid: int(prepared_test.clusters[uid]) for uid in ids},
                      source_generation_fingerprint=spec['fingerprint'],
                      source_best_state_sha256=summary['best_state_sha256'],
                      k3_reference_manifest_sha256=sha256_file(directory / 'PREDICTION_BANK.json'),
                      source_evaluation_fingerprint=metrics['evaluation_fingerprint'],
                      source_evaluation_files=identities,
                      calibration_sha256=sha256_file(calibration_path),
                      source_contract_sha256=sha256_file(source / 'EXECUTION_CONTRACT.json'),
                      source_execution_audit_sha256=sha256_file(source / 'EXECUTION_AUDIT.json'))
    except Exception as exc:
        report.update(error_type=type(exc).__name__, error=str(exc), verified_customers=len(rows))
        raise
    finally:
        report['wall_seconds'] = elapsed(started)
        write_csv(run_dir / 'K3_K5_TEST_SUPPORT_AUDIT.csv', rows)
        dump_json(run_dir / SUPPORT_AUDIT_NAME, report)
    return report


def require_current_support_proof(prepared, run_dir, bank, originals):
    proof_path = Path(run_dir) / SUPPORT_AUDIT_NAME
    proof = load_json(proof_path)
    ids = [uid for uid in prepared.ids if len(originals[uid]['origins_ns'])]
    require(proof.get('status') == 'PASS' and proof.get('verified_customers') == 153 and
            proof.get('ordered_test_customers') == ids and proof.get('k5_role_bank_input_digest') == bank.digest and
            proof.get('original_key_digest') == bank.keys_digest,
            'Current K5 TEST support has not passed the actual K3 array comparison')
    for uid in ids:
        require(canonical_block(uid, originals[uid]['origins_ns'], originals[uid]['y'])[2] ==
                proof['customer_key_target_digests'][uid], 'TEST targets changed after the K3/K5 support proof: ' + uid)
    require(proof.get('calibration_sha256') == sha256_file(Path(run_dir) / 'calibration/CALIBRATION.json'),
            'DEV calibration changed after the exact K3/K5 support proof')
    return {**proof, 'file_sha256': sha256_file(proof_path)}


def _indexed(rows, fields):
    result = {}
    for row in rows:
        key = tuple(int(row[k]) if k == 'seed' else str(row[k]) for k in fields)
        require(key not in result, 'Duplicate paired metric row: ' + str(key))
        result[key] = row
    return result


def _pair(a, b, *, expected_digest, expected_targets, seed=False):
    good = GOOD_SEED if seed else GOOD_CUSTOMER
    field = 'target_count' if seed else 'target_count_per_seed'
    valid = []
    for side, row in (('k3', a), ('k5', b)):
        reason = None
        if row is None:
            reason = 'MISSING_ROW'
        elif row.get('status') not in good or _true(row.get('technical_only', False)):
            reason = str(row.get('status') or 'INVALID_STATUS')
        elif row.get('key_target_digest') != expected_digest or int(row.get(field) or -1) != expected_targets:
            reason = 'KEY_TARGET_SUPPORT_MISMATCH'
        elif not seed and (str(row.get('expected_seeds')) != ','.join(map(str, SEEDS)) or int(row.get('seeds_complete') or 0) != 3):
            reason = 'DECLARED_SEEDS_INCOMPLETE'
        elif any(_finite(row.get(metric)) is None for metric in METRICS):
            reason = 'NONFINITE_OR_MISSING_METRIC'
        valid.append(reason)
    complete = not any(valid)
    row = {'status': 'COMPLETE' if complete else 'INCOMPLETE', 'k3_status': None if a is None else a.get('status'),
           'k5_status': None if b is None else b.get('status'), 'k3_problem': valid[0], 'k5_problem': valid[1],
           'key_target_digest': expected_digest, 'target_count_per_seed': expected_targets,
           'k3_cluster': None if a is None else a.get('cluster'), 'k5_cluster': None if b is None else b.get('cluster'),
           'customer_removal_performed': False}
    for metric in METRICS:
        x = _finite(a.get(metric)) if a else None
        y = _finite(b.get(metric)) if b else None
        row['k3_' + metric] = x if valid[0] is None else None
        row['k5_' + metric] = y if valid[1] is None else None
        row['difference_k5_minus_k3_' + metric] = y - x if complete else None
    g, y = row['k3_mae'], row['k5_mae']
    gain = 100.0 * (g - y) / g if complete and g > 0 else None
    row.update(relative_gain_k5_vs_k3_mae_pct=gain,
               relative_gain_undefined_reason=None if gain is not None else
               'K3_MAE_ZERO' if complete else 'PAIRED_ROW_INCOMPLETE',
               improved=bool(y < g) if complete else None,
               harmed=bool(y > g) if complete else None,
               tied=bool(y == g) if complete else None,
               severe_relative_harm=bool(gain <= -5) if gain is not None else None)
    return row


def _summarize_pairs(rows, expected_n):
    valid = [r for r in rows if r['status'] == 'COMPLETE']
    complete = len(valid) == expected_n and len(rows) == expected_n
    gains = [r['relative_gain_k5_vs_k3_mae_pct'] for r in valid if r['relative_gain_k5_vs_k3_mae_pct'] is not None]
    result = {'status': 'COMPLETE' if complete else 'INCOMPLETE', 'expected_customers': expected_n,
              'complete_customers': len(valid), 'missing_or_failed_customers': expected_n - len(valid),
              'primary_complete': complete, 'statistical_sampling_unit': 'customer_not_customer_times_seed',
              'primary_weighting': 'equal_customers_after_equal_seed_metric_mean',
              'support_reduced': False, 'inferential_tests_performed': False}
    for metric in METRICS:
        for prefix in ('k3_', 'k5_', 'difference_k5_minus_k3_'):
            key = prefix + metric
            result['mean_customer_' + key] = math.fsum(r[key] for r in valid) / expected_n if complete else None
    result.update(mean_customer_relative_gain_pct=math.fsum(gains) / len(gains) if complete and gains else None,
                  median_customer_relative_gain_pct=float(np.median(gains)) if complete and gains else None,
                  worst_customer_relative_gain_pct=min(gains) if complete and gains else None,
                  relative_gain_defined_customers=len(gains), relative_gain_undefined_customers=expected_n-len(gains),
                  improved_customers=sum(r['improved'] for r in valid) if complete else None,
                  harmed_customers=sum(r['harmed'] for r in valid) if complete else None,
                  tie_customers=sum(r['tied'] for r in valid) if complete else None,
                  negative_relative_gain_count=sum(g < 0 for g in gains) if complete else None,
                  severe_relative_harm_count=sum(g <= -5 for g in gains) if complete else None,
                  negative_relative_gain_rate=sum(g < 0 for g in gains)/len(gains) if complete and gains else None,
                  severe_relative_harm_rate=sum(g <= -5 for g in gains)/len(gains) if complete and gains else None,
                  relative_rate_denominator='customers_with_defined_baseline_relative_gain')
    return result


def pair_customer_tables(k3_rows, k5_rows, support, *, models=MODELS, outputs=OUTPUTS, seed_rows=False):
    fields = ('model', 'method', 'customer', 'seed') if seed_rows else ('model', 'method', 'customer')
    left, right = _indexed(k3_rows, fields), _indexed(k5_rows, fields)
    ids = list(support['ordered_test_customers'])
    allowed = {(m, o, uid, seed) if seed_rows else (m, o, uid)
               for m in models for o in outputs for uid in ids for seed in (SEEDS if seed_rows else (None,))}
    require(set(left).issubset(allowed) and set(right).issubset(allowed), 'Unexpected row outside fixed paired comparison matrix')
    result = []
    for model in models:
        for method in outputs:
            for uid in ids:
                for seed in (SEEDS if seed_rows else (None,)):
                    key = (model, method, uid, seed) if seed_rows else (model, method, uid)
                    row = {'model': model, 'method': method, 'customer': uid}
                    if seed_rows:
                        row['seed'] = seed
                    row.update(_pair(left.get(key), right.get(key),
                                     expected_digest=support['customer_key_target_digests'][uid],
                                     expected_targets=int(support['target_counts'][uid]), seed=seed_rows))
                    result.append(row)
    return result


def _method_contrasts(k5_rows, support):
    index = _indexed(k5_rows, ('model', 'method', 'customer'))
    comparisons = [('full_ft_' + variant, 'l2sp_' + variant) for variant in ('raw', 'fixed', 'hierarchical')]
    comparisons += [(method + '_fixed', method + '_hierarchical') for method in ('full_ft', 'l2sp')]
    comparisons += [(method + '_raw', method + '_fixed') for method in ('full_ft', 'l2sp')]
    detail, summary = [], []
    for model in MODELS:
        for baseline, candidate in comparisons:
            group = []
            for uid in support['ordered_test_customers']:
                pair = _pair(index.get((model, baseline, uid)), index.get((model, candidate, uid)),
                             expected_digest=support['customer_key_target_digests'][uid],
                             expected_targets=int(support['target_counts'][uid]))
                # The common pair engine's sides are renamed for within-K5 contrasts.
                renamed = {k.replace('k3_', 'baseline_').replace('k5_', 'candidate_').replace('_k3_', '_baseline_').replace('_k5_', '_candidate_'): v
                           for k, v in pair.items()}
                if renamed.get('relative_gain_undefined_reason') == 'K3_MAE_ZERO':
                    renamed['relative_gain_undefined_reason'] = 'BASELINE_MAE_ZERO'
                detail.append({'model': model, 'baseline_method': baseline, 'candidate_method': candidate,
                               'customer': uid, **renamed})
                group.append(pair)
            totals = _summarize_pairs(group, len(support['ordered_test_customers']))
            summary.append({'model': model, 'baseline_method': baseline, 'candidate_method': candidate,
                            **{k.replace('k3_', 'baseline_').replace('k5_', 'candidate_').replace('_k3_', '_baseline_').replace('_k5_', '_candidate_'): v
                               for k, v in totals.items()}})
    return detail, summary


def post_evaluate_comparison(run_dir, root, *, k3_run_dir=None):
    started = time.monotonic()
    run_dir = Path(run_dir)
    output = run_dir / 'comparison_k3'
    output.mkdir(parents=True, exist_ok=True)
    proof = load_json(run_dir / SUPPORT_AUDIT_NAME)
    require(proof.get('status') == 'PASS' and proof.get('verified_customers') == 153,
            'Paired comparison requires the actual K3/K5 TEST array support proof')
    source, _, source_metrics, _, source_files = _baseline(root, k3_run_dir)
    require(source_metrics['evaluation_fingerprint'] == proof.get('source_evaluation_fingerprint') and
            source_files == proof.get('source_evaluation_files'), 'Accepted K3 metric evidence changed after support proof')
    new_metrics = load_json(run_dir / 'evaluation/METRICS.json')
    for name in ('CUSTOMER.csv', 'CUSTOMER_SEED.csv', 'SEED_SUMMARY.csv', 'SUPPORT.json'):
        identity = new_metrics.get('files', {}).get(name) or {}
        require(file_identity(run_dir / 'evaluation' / name) == {k: identity.get(k) for k in ('sha256', 'bytes')},
                'K5 metric evidence changed before paired comparison: ' + name)
    old_customer, new_customer = read_csv(source / 'evaluation/CUSTOMER.csv'), read_csv(run_dir / 'evaluation/CUSTOMER.csv')
    pairs = pair_customer_tables(old_customer, new_customer, proof)
    seed_pairs = pair_customer_tables(read_csv(source / 'evaluation/CUSTOMER_SEED.csv'),
                                     read_csv(run_dir / 'evaluation/CUSTOMER_SEED.csv'), proof, seed_rows=True)
    summaries, seeds = [], []
    old_overall = {(r['model'], r['method']): r for r in source_metrics.get('summary', [])}
    new_overall = {(r['model'], r['method']): r for r in new_metrics.get('summary', [])}
    old_seeds = _indexed(read_csv(source / 'evaluation/SEED_SUMMARY.csv'), ('model', 'method', 'seed'))
    new_seeds = _indexed(read_csv(run_dir / 'evaluation/SEED_SUMMARY.csv'), ('model', 'method', 'seed'))
    risk_fields = ('mean_gain_pct', 'median_gain_pct', 'worst_gain_pct', 'negative_transfer_rate',
                   'severe_negative_transfer_rate', 'gain_defined_customers', 'gain_undefined_customers',
                   'global_zero_customers', 'improved_count', 'negative_transfer_count',
                   'severe_negative_transfer_count', 'absolute_harm_count_all_customers',
                   'absolute_tie_count_all_customers', 'structural_fallback_customers')
    def reconcile(pair_summary, left, right, context):
        if pair_summary['status'] != 'COMPLETE':
            return
        for side, reference in (('k3', left), ('k5', right)):
            require(reference is not None and reference.get('status') == 'COMPLETE',
                    'Paired reconstruction has no completed source summary: ' + context)
            for metric in METRICS:
                value = _finite(reference.get('mean_customer_' + metric))
                require(value is not None and math.isclose(pair_summary['mean_customer_' + side + '_' + metric],
                        value, rel_tol=1e-10, abs_tol=1e-9), 'Paired reconstruction disagrees with source summary: ' + context)
    for model in MODELS:
        for method in OUTPUTS:
            group = [r for r in pairs if r['model'] == model and r['method'] == method]
            pair_summary = _summarize_pairs(group, 153)
            left_summary, right_summary = old_overall.get((model, method)), new_overall.get((model, method))
            reconcile(pair_summary, left_summary, right_summary, model + '/' + method)
            for side, existing in (('k3', left_summary or {}), ('k5', right_summary or {})):
                for field in risk_fields:
                    pair_summary[side + '_within_partition_vs_Global_' + field] = existing.get(field)
            summaries.append({'model': model, 'method': method, **pair_summary})
            for seed in SEEDS:
                part = [r for r in seed_pairs if r['model'] == model and r['method'] == method and r['seed'] == seed]
                seed_summary = _summarize_pairs(part, 153)
                reconcile(seed_summary, old_seeds.get((model, method, seed)), new_seeds.get((model, method, seed)),
                          model + '/' + method + '/seed' + str(seed))
                seeds.append({'model': model, 'method': method, 'seed': seed,
                              **seed_summary, 'primary_weighting': 'equal_customers_within_single_seed',
                              'single_seed_descriptive_only': True})
    contrasts, contrast_summary = _method_contrasts(new_customer, proof)
    tables = {'CUSTOMER.csv': pairs, 'CUSTOMER_SEED.csv': seed_pairs, 'SUMMARY_64.csv': summaries,
              'SEED_SUMMARY.csv': seeds, 'K5_METHOD_CONTRASTS_CUSTOMER.csv': contrasts,
              'K5_METHOD_CONTRASTS_SUMMARY.csv': contrast_summary}
    identities = {}
    for name, rows in tables.items():
        write_csv(output / name, rows)
        identities[name] = {'rows': len(rows), **file_identity(output / name)}
    complete = all(r['status'] == 'COMPLETE' for r in summaries) and all(r['status'] == 'COMPLETE' for r in seeds)
    report = {'schema': 'JEET_EWELD_K3_K5_PAIRED_COMPARISON_V1', 'status': 'COMPLETE' if complete else 'INCOMPLETE',
              'primary_complete': complete, 'original_customers': 153, 'expected_seeds': list(SEEDS),
              'source_execution_fingerprint': ACCEPTED_K3, 'source_evaluation_fingerprint': source_metrics['evaluation_fingerprint'],
              'k5_evaluation_fingerprint': new_metrics['evaluation_fingerprint'],
              'exact_support_audit_sha256': sha256_file(run_dir / SUPPORT_AUDIT_NAME),
              'tables': identities, 'summary': summaries,
              'statistical_sampling_unit': 'customer_not_customer_times_seed', 'ci_or_p_values_computed': False,
              'k3_results_replaced': False, 'support_reduced': False,
              'paired_averages_reconciled_to_existing_K3_and_K5_overall_and_seed_summaries': True,
              'within_partition_vs_Global_risk_fields_are_existing_evaluation_results': True,
              'scope': 'Post-hoc Spectral K3/K5 partition and cluster-count sensitivity after 2021 observation; membership, channels, local state counts and costs also differ.',
              'pure_K_causal_effect_claim': False, 'three_clustering_algorithms_robustness_claim': False,
              'wall_seconds': elapsed(started), 'at': utc_now()}
    dump_json(output / 'COMPARISON.json', report)
    return report
