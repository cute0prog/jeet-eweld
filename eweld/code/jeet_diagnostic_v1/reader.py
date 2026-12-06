"""Read the accepted K3 arrays, without importing or invoking model code.

All authority comes from immutable, package-pinned run text evidence. The mutable
CURRENT_PREPARATION pointer is deliberately irrelevant. Only consumed hourly
files are opened; the original audit's hashes bind these files to the accepted
experiment. A missing input is a failure, never permission to shrink support.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import time

import numpy as np


HOUR_NS = 3600 * 10**9
DAY_NS = 24 * HOUR_NS
KINDS = ('global', 'scratch', 'full_ft', 'l2sp')


class SourceReadError(ValueError):
    """The requested array is absent or differs from its accepted identity."""


def require(condition, message):
    if not condition:
        raise SourceReadError(message)


def timestamp_ns(value):
    try:
        result = int(np.datetime64(str(value), 'ns').astype(np.int64))
    except (ValueError, TypeError, OverflowError) as exc:
        raise SourceReadError('Invalid timestamp: ' + str(value)) from exc
    require(result != np.iinfo(np.int64).min, 'NaT timestamp is forbidden')
    return result


def uid_key(uid):
    require(isinstance(uid, str) and uid.startswith('U') and uid[1:].isdigit(), 'Invalid customer identifier')
    return int(uid[1:])


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def array_hash(*arrays):
    """Byte-identical definition used by the accepted forecast prediction banks."""
    h = hashlib.sha256()
    for value in arrays:
        arr = np.ascontiguousarray(value)
        h.update(str(arr.dtype).encode('ascii'))
        h.update(json.dumps(list(arr.shape)).encode('ascii'))
        h.update(arr.tobytes())
    return h.hexdigest()


def canonical_metric_digest(customer, origins, y):
    """Scientific metric-row identity from the accepted statistics.canonical_block.

    This intentionally differs from the prediction-bank serialization digest:
    metric rows bind the customer identifier and explicit forecast-key meaning.
    """
    require(isinstance(customer, str) and customer and customer.strip() == customer,
            'Invalid metric customer identity')
    raw = np.asarray(origins)
    require(raw.ndim == 1 and raw.dtype.kind in 'iu', 'Metric origins must be integer nanoseconds')
    t = np.asarray(raw, dtype=np.int64)
    a = np.asarray(y, dtype=np.float64)
    require(a.shape == (len(t), 24) and len(t) > 0, 'Metric targets must be nonempty origins by24')
    require(np.isfinite(a).all(), 'Non-finite metric target')
    require(not np.any(t % DAY_NS) and not np.any(np.diff(t) <= 0),
            'Metric origins must be strictly increasing unique midnights')
    digest = hashlib.sha256()
    digest.update(b'JEET_EWELD_EXACT_TARGET_KEYS_V1\0')
    digest.update(customer.encode('utf-8') + b'\0')
    digest.update(np.asarray(t, dtype='<i8').tobytes())
    digest.update(np.asarray(a, dtype='<f8').tobytes())
    digest.update(b'horizon=24;target=origin+(h-1)hour;all_target_mask=1')
    return digest.hexdigest()


def safe_path(base, relative):
    require(isinstance(relative, str) and relative and '\\' not in relative and ':' not in relative,
            'Unsafe relative input path')
    p = PurePosixPath(relative)
    require(not p.is_absolute() and '..' not in p.parts, 'Input path leaves its accepted root')
    base = Path(base).resolve()
    result = (base / Path(*p.parts)).resolve()
    require(result != base and base in result.parents, 'Input path leaves its accepted root')
    return result


def _read_bytes(path):
    for delay in (0.0, .05, .10, .20, .40, .80):
        if delay:
            time.sleep(delay)
        try:
            return Path(path).read_bytes()
        except PermissionError:
            if delay == .80:
                raise
    raise AssertionError('unreachable')


def checked_bytes(path, identity):
    try:
        data = _read_bytes(path)
    except OSError as exc:
        raise SourceReadError('Required input could not be read: ' + str(path)) from exc
    digest = hashlib.sha256(data).hexdigest()
    require(digest == identity.get('sha256'), 'SHA256 mismatch: ' + str(path))
    if 'bytes' in identity:
        require(len(data) == int(identity['bytes']), 'Byte length mismatch: ' + str(path))
    return data


def _json(data, name):
    try:
        return json.loads(data.decode('utf-8-sig'))
    except (UnicodeError, ValueError) as exc:
        raise SourceReadError('Malformed JSON input: ' + str(name)) from exc


def _csv(data):
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))


def _scalar(data, key):
    require(key in data and np.asarray(data[key]).shape == (), 'Missing/non-scalar NPZ identity: ' + key)
    return str(data[key].item())


def _bool_false(value):
    return value is False or str(value).lower() == 'false'


class SourceReader:
    """Bounded per-customer reader for accepted TEST predictions and TRAIN P10.

    ``inspect`` verifies every pinned control and enumerates required arrays;
    it does not deserialize prediction or hourly arrays. ``customer`` consumes
    two small hourly files. ``predictions`` consumes one customer prediction.
    Returned identities use paths relative to the movable workspace root.
    """

    def __init__(self, root, source_run, pins):
        self.root = Path(root).resolve()
        self.source_run = Path(source_run).resolve()
        self.pins = pins
        self.controls = pins['controls']
        self._control_bytes = {}
        self._banks = {}
        self._windows = None
        self._inspected = False
        self.input_files = {}
        expected = safe_path(self.root, pins['source_run_relative_path'])
        require(self.source_run == expected, 'Source run path does not match the accepted run')

    def _identity(self, path, identity):
        relative = Path(path).resolve().relative_to(self.root).as_posix()
        result = {'relative_path': relative, 'sha256': identity['sha256'], 'bytes': int(identity['bytes'])}
        self.input_files[relative] = result
        return result

    def control(self, relative):
        require(relative in self.controls, 'Unpinned source control: ' + relative)
        if relative not in self._control_bytes:
            path = safe_path(self.source_run, relative)
            data = checked_bytes(path, self.controls[relative])
            self._control_bytes[relative] = data
            self._identity(path, self.controls[relative])
        return _json(self._control_bytes[relative], relative)

    def _job_id(self, model, seed, kind, cluster):
        return f'{model}_seed{int(seed)}_{kind}_' + ('all' if kind == 'global' else 'c' + str(cluster))

    def _bank(self, model, seed, kind, cluster):
        job_id = self._job_id(model, seed, kind, cluster)
        if job_id in self._banks:
            return self._banks[job_id]
        require(job_id in self.jobs, 'Required job is absent: ' + job_id)
        job = self.jobs[job_id]
        relative = f'jobs/{job_id}/predictions/test/PREDICTION_BANK.json'
        bank = self.control(relative)
        require(bank.get('schema') == 'JEET_EWELD8_PREDICTION_BANK_V1', 'Unexpected prediction bank schema')
        require(bank.get('status') == 'COMPLETE' and bank.get('role') == 'test', 'Incomplete/wrong-role prediction bank')
        require(bank.get('job_fingerprint') == job['fingerprint'], 'Prediction bank job fingerprint mismatch')
        require(bank.get('best_state_sha256') == job['best_state_sha256'], 'Prediction bank checkpoint lineage mismatch')
        require(bank.get('unit') == 'kWh' and bank.get('forecast_clipping') is False,
                'Prediction units/clipping differ from accepted experiment')
        require(bank.get('technical_only') is False and bank.get('target_values_used_in_forward') is False,
                'Prediction bank is technical-only or used forward targets')
        require(bank.get('role_customer_support_preserved') is True, 'Prediction bank reports support loss')
        ordered = self.ordered_ids if kind == 'global' else [u for u in self.ordered_ids if self.clusters[u] == cluster]
        actual_ids = [u for u in ordered if u in self.id_set]
        require(bank.get('ordered_ids') == ordered, 'Prediction bank channel membership differs')
        require(set(bank.get('files', {})) == set(actual_ids), 'Prediction bank customer support differs')
        require(int(bank.get('customers', -1)) == len(actual_ids), 'Prediction bank customer count differs')
        require(int(bank.get('origins', -1)) == sum(self.window_counts[u] for u in actual_ids), 'Prediction bank origin count differs')
        if kind == 'global':
            require(bank.get('key_digest') == self.support['actual']['keys_digest'], 'Global bank frozen keys differ')
            require(bank.get('input_digest') == self.support['actual']['value_mask_window_digest'], 'Global bank frozen input digest differs')
        for uid, record in bank['files'].items():
            require(record.get('relative_path') == uid + '.npz', 'Unexpected prediction NPZ relative path')
            require(int(record.get('origins', -1)) == self.window_counts[uid], 'Prediction per-customer support differs')
        self._banks[job_id] = (bank, relative, job)
        return self._banks[job_id]

    def inspect(self):
        missing_controls = []
        for relative, identity in self.controls.items():
            path = safe_path(self.source_run, relative)
            if not path.is_file():
                missing_controls.append(relative)
                continue
            data = checked_bytes(path, identity)
            self._control_bytes[relative] = data
            self._identity(path, identity)
        require(not missing_controls, 'Required accepted controls missing: ' + ', '.join(missing_controls[:20]))
        self.contract = self.control('EXECUTION_CONTRACT.json')
        self.support = self.control('TEST_SUPPORT.json')
        self.audit = self.control('DATA_ACCESS_AUDIT_TEST.json')
        self.calibration = self.control('calibration/CALIBRATION.json')
        require(self.contract.get('execution_fingerprint') == self.pins['execution_fingerprint'], 'Execution fingerprint mismatch')
        require(self.contract.get('status') == 'FROZEN_BEFORE_TEST', 'Source execution contract was not frozen')
        require(self.contract.get('run_relative_path') == self.pins['source_run_relative_path'], 'Frozen source run relative path differs')
        self.models = list(self.pins['models'])
        self.seeds = [int(s) for s in self.pins['seeds']]
        settings = self.contract['settings']
        require(list(settings['models']) == self.models and settings['seeds'] == self.seeds, 'Frozen model/seed plan differs')
        require(int(settings['history']) == 504 and int(settings['horizon']) == 24, 'Frozen H504/h24 differs')
        require(settings['splits']['train'] == ['2018-01-01', '2020-01-01'] and
                settings['splits']['test'] == ['2021-01-01', '2022-01-01'], 'Frozen TRAIN/TEST boundaries differ')
        require(settings.get('prediction_clipping') is None and settings.get('unit') == 'kWh', 'Frozen units/clipping differ')
        self.ordered_ids = list(self.pins['ordered_ids'])
        self.ids = list(self.pins['test_customer_ids'])
        self.id_set = set(self.ids)
        self.clusters = {u: int(v) for u, v in self.pins['fixed_membership'].items()}
        require(self.ordered_ids == sorted(set(self.ordered_ids), key=uid_key), 'Accepted cohort IDs are not unique/in order')
        require(self.ids == sorted(set(self.ids), key=uid_key), 'Accepted TEST IDs are not unique/in order')
        require(set(self.clusters) == set(self.ordered_ids) and self.id_set.issubset(self.clusters), 'Accepted membership keys differ')
        require(self.contract['ordered_ids'] == self.ordered_ids and self.contract['fixed_membership'] == self.clusters, 'Frozen membership differs')
        require(self.support['actual_customer_ids'] == self.ids and self.support['actual']['ids'] == self.ordered_ids,
                'Frozen TEST customer support differs')
        self.window_counts = {u: int(v) for u, v in self.support['actual']['window_counts_per_customer'].items()}
        require(set(self.window_counts) == set(self.ordered_ids), 'Frozen TEST count keys differ')
        require([u for u in self.ordered_ids if self.window_counts[u] > 0] == self.ids, 'Frozen positive TEST support differs')
        require(sum(self.window_counts.values()) == int(self.support['actual']['windows']), 'Frozen TEST total origins differs')
        require(self.audit['cohort_ids'] == self.ordered_ids and self.audit['test_value_access_allowed'] is True, 'Frozen data access cohort/role differs')
        require(self.audit['input_identities'] == self.pins['preparation_identity'] == self.contract['preparation_identity'], 'Preparation identity differs')
        require(self.audit['preparation_relative_path'] == self.pins['preparation_relative_path'], 'Frozen preparation path differs')
        self.preparation_path = safe_path(self.root, self.audit['preparation_relative_path'])
        self.preparation_identity = self.audit['input_identities']
        if 'JOB_REGISTER.json' in self.controls:
            register = self.control('JOB_REGISTER.json')
            rows = register['rows']
        elif 'JOB_REGISTER.csv' in self.controls:
            rows = _csv(self._control_bytes['JOB_REGISTER.csv'])
        else:
            raise SourceReadError('Neither accepted JOB_REGISTER.json nor JOB_REGISTER.csv is pinned')
        self.jobs = {row['job_id']: row for row in rows}
        require(len(self.jobs) == len(rows), 'Duplicate job register rows')
        for row in rows:
            require(row['status'] == 'COMPLETE' and _bool_false(row['technical_only']), 'Incomplete or technical-only registered job')
        required_cache = ['windows_test.csv', 'preparation_summary.json']
        for uid in self.ids:
            required_cache += [f'hourly_pretest/{uid}.npz', f'hourly_test2021/{uid}.npz']
        missing_arrays = []
        for relative in required_cache:
            require(relative in self.audit['consumed_files_verified'], 'Consumed input not bound by accepted audit: ' + relative)
            path = safe_path(self.preparation_path, relative)
            if not path.is_file():
                missing_arrays.append(path.relative_to(self.root).as_posix())
        expected_jobs = set()
        for model in self.models:
            for seed in self.seeds:
                for kind in KINDS:
                    groups = [None] if kind == 'global' else sorted(set(self.clusters.values()))
                    for cluster in groups:
                        job_id = self._job_id(model, seed, kind, cluster)
                        expected_jobs.add(job_id)
                        bank, bank_relative, _ = self._bank(model, seed, kind, cluster)
                        parent = safe_path(self.source_run, bank_relative).parent
                        for uid, info in bank['files'].items():
                            path = safe_path(parent, info['relative_path'])
                            if not path.is_file():
                                missing_arrays.append(path.relative_to(self.root).as_posix())
        require(set(self.jobs) == expected_jobs, 'Registered jobs do not exactly match the frozen model/seed/K3 plan')
        self._inspected = True
        return {'status': 'PASS' if not missing_arrays else 'INPUTS_MISSING',
                'execution_fingerprint': self.pins['execution_fingerprint'], 'controls_verified': len(self.controls),
                'test_customers': len(self.ids), 'test_origins': sum(self.window_counts.values()),
                'test_targets_per_seed': 24 * sum(self.window_counts.values()),
                'prediction_banks_verified': len(self._banks), 'missing_input_count': len(missing_arrays),
                'missing_input_paths': missing_arrays, 'prediction_arrays_opened': False,
                'hourly_arrays_opened': False, 'whole_cache_audit_performed': False}

    def _cache(self, relative, record=None):
        require(relative in self.audit['consumed_files_verified'], 'Cache file was not consumed by accepted experiment: ' + relative)
        identity = self.audit['consumed_files_verified'][relative]
        path = safe_path(self.preparation_path, relative)
        data = checked_bytes(path, identity)
        identity_out = self._identity(path, identity)
        if record is not None:
            record['input_files'].append(identity_out)
        return data

    def _load_windows(self):
        if self._windows is not None:
            return
        protocol = _json(self._cache('preparation_summary.json'), 'preparation_summary.json')['data_protocol']
        require(int(protocol['history_hours']) == 504 and int(protocol['horizon_hours']) == 24 and
                int(protocol['origin_step_hours']) == 24 and int(protocol['cutoff_hour']) == 0 and
                float(protocol['minimum_history_presence_fraction']) == .95, 'Cache protocol geometry differs')
        require(protocol['primary_window_policy'] == 'masked_no_imputation' and
                protocol['mask_meaning'] == 'published_released_value_exists_not_original_observation', 'Cache mask policy differs')
        rows = _csv(self._cache('windows_test.csv'))
        windows = {u: [] for u in self.ordered_ids}
        all_keys = set()
        low, high, base = map(timestamp_ns, ('2021-01-01', '2022-01-01', '2018-01-01'))
        for row in rows:
            uid = row['unique_id']
            require(uid in windows, 'TEST window customer outside frozen cohort')
            t, index = timestamp_ns(row['origin']), int(row['origin_index'])
            require(row['split'] == 'test' and int(row.get('primary_eligible', 1)) == 1, 'TEST window is unapproved')
            require(low <= t and t + DAY_NS <= high and t % DAY_NS == 0, 'TEST origin leaves frozen daily grid')
            require(t == base + index * HOUR_NS and index >= 504, 'TEST origin index mismatch')
            require((uid, t) not in all_keys, 'Duplicate TEST customer/origin key')
            all_keys.add((uid, t))
            windows[uid].append((t, index))
        for uid in windows:
            windows[uid].sort()
            require(len(windows[uid]) == self.window_counts[uid], 'TEST per-customer origin count mismatch: ' + uid)
        frozen_keys = [(uid, t, 24) for uid in self.ordered_ids for t, _ in windows[uid]]
        require(fingerprint(frozen_keys) == self.support['actual']['keys_digest'], 'TEST exact key digest mismatch')
        self._windows = windows

    def validate_shared_inputs(self):
        """Validate shared cache authority even when every customer is resumed.

        Calling this at every diagnostic launch prevents completed-customer
        reuse from bypassing the frozen windows/protocol file identities.
        """
        require(self._inspected, 'Call inspect before validating shared inputs')
        self._load_windows()
        result = []
        for relative in ('preparation_summary.json', 'windows_test.csv'):
            # Re-read on every public call: a previously parsed window table
            # must not conceal a later edit of its source bytes.
            self._cache(relative)
            path = safe_path(self.preparation_path, relative)
            result.append(dict(self.input_files[path.relative_to(self.root).as_posix()]))
        return result

    def _hourly(self, uid, directory, start, end, record):
        content = self._cache(f'{directory}/{uid}.npz', record)
        try:
            with np.load(io.BytesIO(content), allow_pickle=False) as arrays:
                require(_scalar(arrays, 'unique_id') == uid, 'Hourly customer identity mismatch')
                require(_scalar(arrays, 'grid_start') == start and _scalar(arrays, 'grid_end_exclusive') == end, 'Hourly grid boundary mismatch')
                require(_scalar(arrays, 'preparation_fingerprint') == self.preparation_identity['preparation_fingerprint'], 'Hourly preparation fingerprint mismatch')
                y = np.asarray(arrays['y'], dtype=np.float64).copy()
                mask = np.asarray(arrays['released_mask']).copy()
        except (KeyError, OSError, ValueError) as exc:
            if isinstance(exc, SourceReadError):
                raise
            raise SourceReadError('Unreadable hourly NPZ: ' + uid) from exc
        require(y.ndim == 1 and mask.shape == y.shape, 'Hourly array shape mismatch')
        require(len(y) == (timestamp_ns(end) - timestamp_ns(start)) // HOUR_NS, 'Hourly declared grid length mismatch')
        require(np.isfinite(y).all(), 'Hourly values contain non-finite data')
        require(np.isin(mask, [0, 1]).all(), 'Hourly released mask is not binary')
        require(np.all(y[mask == 0] == 0), 'Unreleased hourly storage must remain neutral zero')
        return y, mask.astype(np.uint8)

    def customer(self, uid):
        require(self._inspected, 'Call inspect before consuming source arrays')
        require(uid in self.id_set, 'Customer outside frozen TEST support')
        self._load_windows()
        shared = [dict(self.input_files[safe_path(self.preparation_path, relative).relative_to(self.root).as_posix()])
                  for relative in ('preparation_summary.json', 'windows_test.csv')]
        record = {'customer_id': uid, 'cluster': self.clusters[uid], 'input_files': shared}
        a, am = self._hourly(uid, 'hourly_pretest', '2018-01-01', '2021-01-01', record)
        b, bm = self._hourly(uid, 'hourly_test2021', '2021-01-01', '2022-01-01', record)
        train_hours = (timestamp_ns('2020-01-01') - timestamp_ns('2018-01-01')) // HOUR_NS
        record['train_y'] = a[:train_hours].copy()
        record['train_mask'] = am[:train_hours].copy()
        y, mask = np.concatenate((a, b)), np.concatenate((am, bm))
        origins, targets, s24, s168 = [], [], [], []
        for t, index in self._windows[uid]:
            hm, tm = mask[index - 504:index], mask[index:index + 24]
            require(len(tm) == 24 and tm.all() and hm.sum() >= math.ceil(.95 * 504), 'Frozen TEST window no longer passes released mask contract')
            origins.append(t)
            targets.append(y[index:index + 24])
            for lag, target in ((24, s24), (168, s168)):
                donor_mask = mask[index - lag:index - lag + 24]
                require(donor_mask.all(), 'Seasonal-naive donor unavailable; frozen support cannot be reduced')
                target.append(y[index - lag:index - lag + 24])
        record['origins_ns'] = np.asarray(origins, dtype=np.int64)
        record['y'] = np.stack(targets).astype(np.float64, copy=False)
        record['naive24'] = np.stack(s24).astype(np.float64, copy=False)
        record['naive168'] = np.stack(s168).astype(np.float64, copy=False)
        record['bank_key_target_digest'] = array_hash(record['origins_ns'].astype('<i8'), record['y'].astype('<f8'))
        record['key_target_digest'] = canonical_metric_digest(uid, record['origins_ns'], record['y'])
        record['key_digest'] = fingerprint({'uid': uid, 'origins_ns': origins, 'horizon': 24, 'unit': 'kWh'})
        return record

    def predictions(self, model, seed, kind, uid, customer_record):
        require(self._inspected, 'Call inspect before consuming source arrays')
        require(model in self.models and int(seed) in self.seeds and kind in KINDS, 'Unplanned model/seed/prediction kind')
        require(uid in self.id_set and customer_record['customer_id'] == uid, 'Prediction customer differs from its target record')
        bank, relative, job = self._bank(model, seed, kind, self.clusters[uid])
        info = bank['files'][uid]
        require(info['key_target_digest'] == customer_record['bank_key_target_digest'], 'Prediction-bank exact target/key digest mismatch')
        require(info['key_digest'] == customer_record['key_digest'], 'Prediction-bank exact key digest mismatch')
        path = safe_path(safe_path(self.source_run, relative).parent, info['relative_path'])
        content = checked_bytes(path, info)
        try:
            with np.load(io.BytesIO(content), allow_pickle=False) as data:
                require(_scalar(data, 'customer_id') == uid and _scalar(data, 'role') == 'test' and _scalar(data, 'unit') == 'kWh', 'Prediction NPZ customer/role/unit mismatch')
                require(_scalar(data, 'job_fingerprint') == job['fingerprint'], 'Prediction NPZ job fingerprint mismatch')
                origins = np.asarray(data['origins_ns'])
                y = np.asarray(data['y'])
                prediction = np.asarray(data['prediction'], dtype=np.float64).copy()
                require(origins.dtype.kind in 'iu' and origins.shape == customer_record['origins_ns'].shape and np.array_equal(origins, customer_record['origins_ns']), 'Prediction NPZ exact origin keys mismatch')
                require(y.shape == customer_record['y'].shape and np.array_equal(y, customer_record['y']), 'Prediction NPZ exact target values mismatch')
                require(array_hash(origins.astype('<i8'), y.astype('<f8')) == info['key_target_digest'], 'Prediction NPZ target digest mismatch')
        except (KeyError, OSError, ValueError) as exc:
            if isinstance(exc, SourceReadError):
                raise
            raise SourceReadError('Unreadable prediction NPZ: ' + str(path)) from exc
        require(prediction.shape == customer_record['y'].shape, 'Prediction array shape mismatch')
        require(np.isfinite(prediction).all(), 'Non-finite prediction array')
        customer_record['input_files'].append(self._identity(path, info))
        return prediction
