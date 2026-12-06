"""No-fit K5 error contributions on unchanged TEST support and TRAIN P10.

The evaluation loop supplies the already validated arrays. No model is loaded or
called here. The diagnostic cannot replace an incomplete prediction by zero,
clip forecasts, remove a customer, or select a new threshold from TEST values.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math
from pathlib import Path

import numpy as np

from .common import MODELS, OUTPUTS, SEEDS, dump_json, file_identity, require, write_csv
from .statistics import _cells, _prediction, blend_predictions, canonical_block

TARGET_BINS = ('ZERO', 'NEGATIVE', 'SMALL_POSITIVE', 'OTHER_POSITIVE')
PREDICTION_SIGNS = ('NEGATIVE', 'ZERO', 'POSITIVE')
NAIVE = ('seasonal_naive_24h', 'seasonal_naive_168h')
TRAIN_HOURS = 17520


def resolved_outputs(model, cluster, raw, statuses, calibration):
    """Same approved blend order and structural handling as statistics.py."""
    # Shape/finite handling is performed by _prediction, used by the frozen scorer.
    values = raw
    g = values.get('global')
    result = {'global': g, 'scratch': values.get('scratch')}
    cells = _cells(calibration)
    for method in ('full_ft', 'l2sp'):
        value = values.get(method)
        if statuses.get(method, {}).get('status') == 'STRUCTURAL_GLOBAL_FALLBACK' and value is not None:
            require(g is not None and np.array_equal(value, g), 'Diagnostic structural fallback differs from Global')
        result[method + '_raw'] = value
        cell = cells.get((model, method, cluster))
        for variant in ('fixed', 'hierarchical'):
            valid = (g is not None and value is not None and cell is not None and
                     cell.get('status') in ('COMPLETE', 'STRUCTURAL_GLOBAL_FALLBACK') and
                     not cell.get('technical_only', False))
            result[method + '_' + variant] = blend_predictions(g, value, cell['lambda_' + variant]) if valid else None
    return result


def target_masks(y, threshold):
    y = np.asarray(y, dtype=np.float64)
    require(np.isfinite(y).all(), 'Diagnostic target contains nonfinite values')
    small = (y > 0) & (y <= threshold) if threshold is not None else np.zeros_like(y, dtype=bool)
    result = {'ZERO': y == 0, 'NEGATIVE': y < 0, 'SMALL_POSITIVE': small,
              'OTHER_POSITIVE': (y > 0) & ~small}
    require(np.all(sum(mask.astype(np.uint8) for mask in result.values()) == 1),
            'Target bins must partition the unchanged original support')
    return result


def bin_contributions(y, prediction, threshold):
    """Return additive MAE/sMAPE terms divided by original target count."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(prediction, dtype=np.float64)
    require(y.shape == p.shape and y.size > 0 and np.isfinite(p).all(),
            'Diagnostic needs finite predictions on every original target')
    masks = target_masks(y, threshold)
    signs = {'NEGATIVE': p < 0, 'ZERO': p == 0, 'POSITIVE': p > 0}
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        absolute = np.abs(y - p)
        denominator = np.abs(y) + np.abs(p)
        smape = np.zeros_like(absolute)
        np.divide(200.0 * absolute, denominator, out=smape, where=denominator > 0)
    require(np.isfinite(absolute).all() and np.isfinite(smape).all(), 'Diagnostic arithmetic overflow')
    rows = []
    for target_bin in TARGET_BINS:
        for sign in PREDICTION_SIGNS:
            mask = masks[target_bin] & signs[sign]
            count = int(mask.sum())
            rows.append({'target_bin': target_bin, 'prediction_sign': sign, 'target_count': count,
                         'target_fraction': count / y.size,
                         'mae_contribution': float(absolute[mask].sum()) / y.size,
                         'smape_contribution': float(smape[mask].sum()) / y.size,
                         'original_target_count': int(y.size)})
    require(sum(r['target_count'] for r in rows) == y.size, 'Diagnostic cross-bins lost original targets')
    return rows


class TargetContributionDiagnostic:
    def __init__(self, prepared, expected_ids, calibration):
        self.ids = list(expected_ids)
        self.calibration = calibration
        self.thresholds = {}
        self.threshold_rows = []
        self.facts = {}
        self.stats = defaultdict(lambda: defaultdict(list))
        self.valid = Counter()
        self.failures = []
        self.seen = set()
        for uid in self.ids:
            values, mask = prepared.series(uid, 'train')
            values, mask = np.asarray(values)[:TRAIN_HOURS], np.asarray(mask)[:TRAIN_HOURS]
            require(len(values) == TRAIN_HOURS and mask.shape == values.shape,
                    'P10 requires the exact 2018-2019 TRAIN grid: ' + uid)
            positive = values[(mask == 1) & (values > 0)]
            threshold = float(np.quantile(positive, 0.1)) if len(positive) else None
            self.thresholds[uid] = threshold
            self.threshold_rows.append({'customer': uid, 'threshold': threshold,
                'train_hour_count': TRAIN_HOURS, 'train_positive_hour_count': int(len(positive)),
                'train_negative_hour_count': int(((mask == 1) & (values < 0)).sum()),
                'train_zero_hour_count': int(((mask == 1) & (values == 0)).sum()),
                'threshold_rule': 'linear_quantile_0.10_of_released_TRAIN_positive_values',
                'status': 'DEFINED' if threshold is not None else 'NO_TRAIN_POSITIVE_VALUES',
                'undefined_threshold_policy': 'small_positive_empty_other_positive_retained',
                'test_values_used_for_threshold': False})

    def add(self, model, customer, cluster, seed, original, raw, statuses, scored_rows):
        key = (model, customer, int(seed))
        require(key not in self.seen and customer in self.ids and int(seed) in SEEDS,
                'Duplicate or unexpected diagnostic customer-seed block')
        self.seen.add(key)
        y = np.asarray(original['y'], dtype=np.float64)
        digest = canonical_block(customer, original['origins_ns'], y)[2]
        masks = target_masks(y, self.thresholds[customer])
        fact = {'customer': customer, 'cluster': cluster, 'target_count': int(y.size),
                'key_target_digest': digest, 'threshold': self.thresholds[customer],
                'target_min': float(y.min()), 'target_max': float(y.max()),
                'target_characterization': 'ALL_ZERO' if np.all(y == 0) else
                    'CONSTANT_NONZERO' if np.all(y == y.flat[0]) else 'VARYING',
                **{name.lower() + '_target_count': int(mask.sum()) for name, mask in masks.items()}}
        require(self.facts.setdefault(customer, fact) == fact, 'Diagnostic targets changed across model/seed')
        clean = {m: _prediction(raw.get(m), y, statuses.get(m))[0] for m in ('global', 'scratch', 'full_ft', 'l2sp')}
        outputs = resolved_outputs(model, cluster, clean, statuses, self.calibration)
        outputs.update({name: original['seasonal_' + ('24' if name.endswith('24h') else '168')]
                        for name in NAIVE})
        scored = {r['method']: r for r in scored_rows}
        for method in OUTPUTS + NAIVE:
            value = outputs[method]
            if value is None or np.asarray(value).shape != y.shape or not np.isfinite(value).all():
                self.failures.append({'model': model, 'method': method, 'customer': customer, 'seed': seed,
                    'status': 'PREDICTION_UNAVAILABLE' if method in OUTPUTS else 'INCOMPLETE_SEASONAL_DONORS',
                    'original_target_count': int(y.size), 'original_support_retained': True})
                continue
            rows = bin_contributions(y, value, self.thresholds[customer])
            if method in OUTPUTS:
                row = scored[method]
                for metric in ('mae', 'smape'):
                    actual = math.fsum(r[metric + '_contribution'] for r in rows)
                    require(row.get(metric) is not None and math.isclose(actual, float(row[metric]), rel_tol=1e-10, abs_tol=1e-9),
                            'No-fit bin arithmetic disagrees with unchanged scorer: ' + method + '/' + metric)
            self.valid[(model, method)] += 1
            for row in rows:
                item = self.stats[(model, method, row['target_bin'], row['prediction_sign'])]
                for field in ('mae_contribution', 'smape_contribution', 'target_fraction', 'target_count'):
                    item[field].append(row[field])

    def finish(self, directory, evaluation_tables):
        directory = Path(directory)
        expected_blocks = len(self.ids) * len(SEEDS)
        require(set(self.facts) == set(self.ids), 'Diagnostic original customer support is incomplete')
        contribution_rows, reconciliation = [], []
        official = {(r['model'], r['method']): r for r in evaluation_tables['summary']}
        for model in MODELS:
            for method in OUTPUTS + NAIVE:
                complete = self.valid[(model, method)] == expected_blocks
                group = []
                for target_bin in TARGET_BINS:
                    for sign in PREDICTION_SIGNS:
                        item = self.stats[(model, method, target_bin, sign)]
                        row = {'model': model, 'method': method, 'target_bin': target_bin,
                               'prediction_sign': sign, 'status': 'COMPLETE' if complete else 'INCOMPLETE',
                               'expected_customers': len(self.ids), 'expected_seeds': ','.join(map(str, SEEDS)),
                               'complete_customer_seed_blocks': self.valid[(model, method)],
                               'expected_customer_seed_blocks': expected_blocks,
                               'denominator': 'original_customer_targets_then_equal3seed_then_equal153customer',
                               'statistical_sampling_unit': 'customer_not_customer_times_seed'}
                        for field in ('mae_contribution', 'smape_contribution', 'target_fraction'):
                            row[field] = math.fsum(item[field]) / expected_blocks if complete else None
                        row['bin_target_occurrences_all_seeds'] = sum(item['target_count']) if complete else None
                        contribution_rows.append(row)
                        group.append(row)
                if method in OUTPUTS:
                    rec = {'model': model, 'method': method, 'status': 'INCOMPLETE', 'support_reduced': False}
                    for metric in ('mae', 'smape'):
                        value = math.fsum(r[metric + '_contribution'] for r in group) if complete else None
                        reference = official[(model, method)].get('mean_customer_' + metric)
                        rec['reconstructed_' + metric] = value
                        rec['official_' + metric] = reference
                        rec['difference_' + metric] = value - reference if value is not None and reference is not None else None
                    if complete and official[(model, method)]['status'] == 'COMPLETE':
                        require(all(math.isclose(rec['reconstructed_' + metric], rec['official_' + metric],
                                                 rel_tol=1e-10, abs_tol=1e-9) for metric in ('mae', 'smape')),
                                'No-fit population contribution does not sum to official full-support result')
                        rec['status'] = 'PASS'
                    reconciliation.append(rec)
        target_support = []
        for name in TARGET_BINS:
            field = name.lower() + '_target_count'
            target_support.append({'target_bin': name,
                'target_count_per_seed': sum(f[field] for f in self.facts.values()),
                'equal_customer_target_fraction': math.fsum(f[field]/f['target_count'] for f in self.facts.values())/len(self.ids),
                'customers_with_bin': sum(f[field] > 0 for f in self.facts.values()),
                'customers_all_targets_in_bin': sum(f[field] == f['target_count'] for f in self.facts.values())})
        files = {}
        for name, rows in (('TARGET_BIN_CONTRIBUTIONS.csv', contribution_rows), ('NOFIT_RECONCILIATION.csv', reconciliation),
                           ('TRAIN_P10_THRESHOLDS.csv', self.threshold_rows), ('TEST_TARGET_FACTS.csv', list(self.facts.values())),
                           ('TARGET_SUPPORT_COMPOSITION.csv', target_support), ('NOFIT_FAILURES.csv', self.failures)):
            write_csv(directory / name, rows)
            files[name] = {'rows': len(rows), **file_identity(directory / name)}
        complete = all(r['status'] == 'PASS' for r in reconciliation)
        report = {'schema': 'JEET_EWELD_K5_NOFIT_CONTRIBUTIONS_V1', 'status': 'COMPLETE' if complete else 'INCOMPLETE',
                  'original_customers': len(self.ids), 'declared_seeds': list(SEEDS), 'files': files,
                  'prediction_arrays_already_loaded_by_evaluation': True, 'training_or_prediction_calls': 0,
                  'threshold_values_from_TRAIN_only': True, 'test_selected_threshold': False,
                  'clipping_or_zero_substitution': False, 'customer_removal_or_support_reduction': False,
                  'metric_definition_changed': False, 'ci_or_p_values_computed': False,
                  'scope': 'Post-hoc additive zero/negative/TRAIN-positive-P10/other-positive error contributions on original TEST support.',
                  'negative_prediction_and_zero_target_contributions_overlap': True,
                  'all_zero_customer_fact_scope': 'approved_TEST_targets_only_not_full_calendar_year'}
        dump_json(directory / 'NOFIT_DIAGNOSTIC.json', report)
        return report
