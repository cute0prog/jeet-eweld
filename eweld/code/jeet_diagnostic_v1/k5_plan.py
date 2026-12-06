"""Read-only K5 planning and allowlisted source evidence collection.

This phase deliberately has no train/predict/cluster-fit implementation. A plan
fingerprint is not an execution fingerprint. Missing local evidence is reported
without fabricating memberships or silently regenerating model predictions.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import time
import uuid
import zipfile

MODELS = ('dlinear', 'nlinear', 'tide', 'tsmixer', 'itransformer', 'patchtst', 'nbeats', 'nhits')
SEEDS = (42, 123, 777)
K5_SIZES = (41, 41, 36, 18, 20)
ACCEPTED_K3 = '826ed2c65a037a1f92bd70211f02b73f17e9a20931861410b53132cb3414fd94'
EXPECTED_SHARED_COMMON_SHA256 = 'c482c7e957dd52cecc283ec6857327ad77f6d38cee083d6e17bdfc6ebf62056e'
MAX_TEXT_BYTES = 4 * 1024 * 1024
MAX_CONTEXT_BYTES = 12 * 1024 * 1024
MAX_ARCHIVE_BYTES = 64 * 1024 * 1024


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _canonical(value):
    return _sha(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8'))


def _plain_path(path):
    """Reject symlink/junction ancestors without inspecting external processes."""
    p = Path(path).absolute()
    for current in (p, *p.parents):
        if current.exists():
            s = current.lstat()
            if stat.S_ISLNK(s.st_mode) or getattr(s, 'st_file_attributes', 0) & 0x400:
                raise ValueError('Reparse/symlink path is not accepted: ' + str(current))
    return p


def _inside(root, path):
    p = _plain_path(path).resolve()
    if not p.is_relative_to(root):
        raise ValueError('Path leaves the EWELD workspace: ' + str(p))
    return p


def _read(path, limit=MAX_TEXT_BYTES):
    p = _plain_path(path)
    if not p.is_file():
        raise FileNotFoundError(str(p))
    if p.stat().st_size > limit:
        raise ValueError('Source text exceeds declared size limit: ' + str(p))
    for attempt in range(5):
        try:
            return p.read_bytes()
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(.1 * (attempt + 1))


def _json(path):
    return json.loads(_read(path).decode('utf-8-sig'))


def _write(path, value):
    p = _plain_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = value if isinstance(value, bytes) else value.encode('utf-8')
    temporary = p.with_name(p.name + '.tmp_' + uuid.uuid4().hex)
    with temporary.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(6):
        try:
            os.replace(temporary, p)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(.1 * (attempt + 1))


def _write_json(path, value):
    _write(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def _tokens(value):
    """Recursive typed metadata, not merely an occurrence in narrative text."""
    result = []
    if isinstance(value, dict):
        for k, v in value.items():
            if isinstance(v, (str, int, float, bool)):
                result.append((str(k).lower(), v))
            result.extend(_tokens(v))
    elif isinstance(value, list):
        for v in value:
            result.extend(_tokens(v))
    return result


def _manifest_bound(value, digest, filename):
    """A manifest row must bind actual bytes and a matching candidate path."""
    if isinstance(value, dict):
        if value.get('sha256') == digest:
            named = [str(value.get(k, '')).replace('\\', '/') for k in ('path', 'relative_path', 'file', 'name', 'filename')]
            if any(x and Path(x).name == filename for x in named):
                return True
        for k, v in value.items():
            if isinstance(v, dict) and v.get('sha256') == digest and Path(str(k).replace('\\', '/')).name == filename:
                return True
            if isinstance(v, str) and v == digest and Path(str(k).replace('\\', '/')).name == filename:
                return True
            if _manifest_bound(v, digest, filename):
                return True
    elif isinstance(value, list):
        return any(_manifest_bound(v, digest, filename) for v in value)
    return False


def parse_membership_csv(payload, origin, expected_ids):
    """Recognize the saved review's wide or explicit long assignment form.

    Counts alone never prove method/seed provenance. The caller separately checks
    a source-manifest hash and matching preparation/cohort identity metadata.
    """
    rows = list(csv.DictReader(io.StringIO(payload.decode('utf-8-sig'))))
    if not rows:
        raise ValueError('Empty membership CSV')
    names = list(rows[0])
    normalized = {re.sub(r'[^a-z0-9]+', '_', k.lower()).strip('_'): k for k in names}
    uid = next((normalized[k] for k in ('unique_id', 'customer', 'customer_id', 'uid') if k in normalized), None)
    if uid is None:
        raise ValueError('No explicit customer identifier column')
    wide = next((normalized[k] for k in ('spectral_nn_k05', 'spectral_nn_k5', 'spectral_k05', 'spectral_k5', 'spectral_nn_k05_seed42', 'spectral_nn_k5_seed42') if k in normalized), None)
    method_col = next((normalized[k] for k in ('method', 'algorithm', 'clustering_method') if k in normalized), None)
    seed_col = next((normalized[k] for k in ('seed', 'cluster_seed', 'random_state') if k in normalized), None)
    label = wide or next((normalized[k] for k in ('cluster_label', 'label', 'cluster', 'cluster_id') if k in normalized), None)
    if label is None:
        raise ValueError('No recognized Spectral K5 or cluster label column')
    name_norm = re.sub(r'[^a-z0-9]+', '_', str(origin).lower())
    method_proven = bool(wide) or ('spectral' in name_norm and re.search(r'k0?5', name_norm) is not None)
    seed_proven = bool(re.search(r'seed_?42(?:_|\.|$)', name_norm)) or 'seed42' in str(wide).lower()
    selected = []
    for r in rows:
        if method_col:
            m = str(r[method_col]).lower()
            if not ('spectral' in m and re.search(r'k0?5', m)):
                continue
            method_proven = True
        if seed_col:
            if str(r[seed_col]).strip() != '42':
                continue
            seed_proven = True
        selected.append(r)
    mapping = {}
    for r in selected:
        u = str(r[uid]).strip()
        if not re.fullmatch(r'U[0-9]+', u) or u in mapping:
            raise ValueError('Invalid or duplicate membership customer: ' + u)
        raw = str(r[label]).strip()
        if raw not in ('0', '1', '2', '3', '4'):
            raise ValueError('K5 labels must be explicit integers 0 through 4')
        mapping[u] = int(raw)
    sizes = [sum(v == c for v in mapping.values()) for c in range(5)]
    if set(mapping) != set(expected_ids) or len(mapping) != 156 or sizes != list(K5_SIZES):
        raise ValueError('Membership differs from fixed 156 cohort or ordered K5 sizes 41/41/36/18/20')
    if not method_proven or not seed_proven:
        raise ValueError('CSV/path does not explicitly identify Spectral K5 seed42; counts alone are insufficient')
    canonical = [[u, mapping[u]] for u in sorted(mapping, key=lambda u: int(u[1:]))]
    return {'mapping': dict(canonical), 'cluster_sizes': sizes, 'assignment_digest': _canonical(canonical), 'method': 'spectral_nn_k05', 'cluster_seed': 42, 'parsed_column': label}


def _review_files(directory):
    """Bounded, targeted discovery; never traverse inputs/cache/model jobs."""
    found = []
    if not directory.is_dir():
        return found
    for folder, dirs, files in os.walk(directory, followlinks=False):
        base = Path(folder)
        _plain_path(base)
        dirs[:] = sorted(d for d in dirs if d not in {'inputs', 'cache', 'jobs', 'predictions', 'checkpoints', '__pycache__', '.git'} and len((base / d).relative_to(directory).parts) <= 6)
        for name in sorted(files):
            p = base / name
            if p.suffix.lower() in {'.json', '.csv'} and p.stat().st_size <= MAX_TEXT_BYTES:
                _plain_path(p)
                found.append(p)
                if len(found) > 2500:
                    raise ValueError('Cluster review discovery exceeded 2500 small files; supply -Membership explicitly')
    return found


def _candidate_context(paths, read):
    contexts = []
    used = 0
    for path in paths:
        if str(path).lower().endswith('.json'):
            try:
                b = read(path)
                used += len(b)
                if used > MAX_CONTEXT_BYTES:
                    break
                contexts.append((str(path), json.loads(b.decode('utf-8-sig'))))
            except (OSError, ValueError, UnicodeError):
                continue
    return contexts


def _identity_contexts(origin, contexts):
    """Keep preparation evidence within this assignment's saved report/run.

    A collection may contain several comparison runs. A manifest elsewhere may
    bind an exact file hash, but a different run's cohort metadata must not make
    this assignment eligible. JSON below sibling report/run directories is not
    used, even when its values happen to match the accepted baseline.
    """
    path = Path(str(origin).replace('\\', '/'))
    parent = path.parent
    if parent.name.lower() in {'tables', 'assignments', 'labels', 'memberships'}:
        parent = parent.parent
    for ancestor in path.parents:
        if ancestor.parent.name.lower() in {'runs', 'reports'}:
            parent = ancestor
            break
    return [(name, value) for name, value in contexts
            if Path(str(name).replace('\\', '/')).is_relative_to(parent)]


def find_membership(root, contract, membership=None):
    expected_ids = contract['ordered_ids']
    identity = contract['preparation_identity']
    candidates, rejected, scanned = [], [], []

    def assess(origin, payload, contexts, archive=None):
        try:
            parsed = parse_membership_csv(payload, origin, expected_ids)
            digest = _sha(payload)
            binding = [name for name, v in contexts if _manifest_bound(v, digest, Path(str(origin)).name)]
            identity_matches = []
            for name, value in _identity_contexts(origin, contexts):
                tokens = _tokens(value)
                if all(any(key == k and val == identity[k] for key, val in tokens)
                       for k in ('preparation_fingerprint', 'cohort_fingerprint')):
                    identity_matches.append(name)
            record = {**parsed, 'source_path': str(origin), 'source_archive': archive, 'csv_sha256': digest, 'bytes': len(payload), 'manifest_binding_documents': binding, 'matching_identity_documents': identity_matches, 'preparation_identity_matches': bool(identity_matches), 'provenance_verified': bool(binding) and bool(identity_matches)}
            candidates.append((record, payload, contexts))
        except (ValueError, UnicodeError) as exc:
            rejected.append({'path': str(origin), 'reason': str(exc)})

    if membership:
        candidate = _inside(root, membership)
        # The saved report usually stores tables under one run directory.
        folder = candidate.parent.parent if candidate.parent.name.lower() in {'tables', 'assignments', 'labels'} else candidate.parent
        paths = _review_files(folder)
        contexts = _candidate_context(paths, _read)
        assess(candidate, _read(candidate), contexts)
        scanned.append(str(folder))
    else:
        results = root / 'eweld/results'
        roots = sorted(p for p in results.glob('*') if p.is_dir() and 'cluster' in p.name.lower()) if results.is_dir() else []
        for folder in roots:
            scanned.append(str(folder))
            paths = _review_files(folder)
            contexts = _candidate_context(paths, _read)
            for p in paths:
                if p.suffix.lower() == '.csv' and any(x in p.name.lower() for x in ('member', 'assign', 'label')):
                    assess(p, _read(p), contexts)
        returns = results / 'returns'
        for p in sorted(returns.glob('*CLUSTER_COMPARE_RESULT*.zip'))[-20:] if returns.is_dir() else []:
            scanned.append(str(p))
            _plain_path(p)
            if p.stat().st_size > MAX_ARCHIVE_BYTES:
                rejected.append({'path': str(p), 'reason': 'Archive exceeds 64 MiB discovery limit; use extracted -Membership'})
                continue
            try:
                with zipfile.ZipFile(p) as z:
                    small = [i.filename for i in z.infolist() if not i.is_dir() and i.file_size <= MAX_TEXT_BYTES and Path(i.filename).suffix.lower() in {'.json', '.csv'}]
                    if len(small) > 2500:
                        raise ValueError('Archive contains more than2500 small review files; use an extracted -Membership path')
                    contexts = _candidate_context(small, z.read)
                    for n in small:
                        if n.lower().endswith('.csv') and any(x in Path(n).name.lower() for x in ('member', 'assign', 'label')):
                            assess(n, z.read(n), contexts, archive=str(p))
            except (OSError, ValueError, zipfile.BadZipFile) as exc:
                rejected.append({'path': str(p), 'reason': type(exc).__name__ + ': ' + str(exc)})
    verified = [x for x in candidates if x[0]['provenance_verified']]
    assignment_digests = sorted({r[0]['assignment_digest'] for r in verified})
    selected = verified[0] if len(assignment_digests) == 1 else None
    status = 'VERIFIED_STORED_SPECTRAL_K5_SEED42' if selected else 'AMBIGUOUS_VERIFIED_ASSIGNMENTS' if len(assignment_digests) > 1 else 'STORED_MEMBERSHIP_OR_PROVENANCE_MISSING'
    return {'status': status, 'scanned_locations': scanned, 'candidate_summaries': [{k: v for k, v in r.items() if k != 'mapping'} for r, _, _ in candidates], 'rejected': rejected, 'selected': selected}


def _snapshot_sources(root, run, output):
    relative = {'tools/COMMON.ps1', 'tools/JEET.ps1', 'eweld/code/jeet_portable/common.py', 'eweld/code/jeet_portable/gpu_observer.py', 'eweld/scripts/14_CLUSTER_COMPARE.ps1', 'eweld/scripts/15_FORECAST_K3_8MODEL.ps1', 'eweld/configs/CLUSTER_COMPARE_V1.json', 'eweld/configs/CLUSTER_COMPARE_V1_SOURCE_MANIFEST.json', 'eweld/configs/source_reference/stage06e_k5_partition_bank.json', 'eweld/code/vendor/jeet_stage06e/k5_partition_bank.py', '.local/CURRENT_PREPARATION.json'}
    scripts = root / 'eweld/scripts'
    if scripts.is_dir():
        for p in scripts.iterdir():
            if p.is_file() and p.suffix.lower() in {'.ps1', '.py', '.json'} and 'forecast' in p.name.lower() and 'concurrent' in p.name.lower():
                relative.add(p.relative_to(root).as_posix())
    for prefix in ['eweld/code/jeet_forecast_v1', 'eweld/code/jeet_cluster_review', 'eweld/configs/forecast_k3_8model_v1']:
        base = root / prefix
        if base.is_dir():
            for p in base.rglob('*'):
                if p.is_file() and '__pycache__' not in p.parts and p.suffix.lower() in {'.py', '.json', '.txt', '.md'}:
                    relative.add(p.relative_to(root).as_posix())
    for name in ('EXECUTION_CONTRACT.json', 'RUN_STATUS.json', 'EXECUTION_AUDIT.json'):
        relative.add((run / name).relative_to(root).as_posix())
    for model in MODELS:
        for seed in SEEDS:
            for name in ('FORECAST_JOB.json', 'training_summary.json', 'best_state_identity.json'):
                relative.add((run / 'jobs' / f'{model}_seed{seed}_global_all' / name).relative_to(root).as_posix())
    records, missing, omitted = [], [], []
    total = 0
    for name in sorted(relative):
        src = _inside(root, root / name)
        if not src.is_file():
            missing.append(name)
            continue
        if src.stat().st_size > MAX_TEXT_BYTES:
            omitted.append({'path': name, 'reason': 'PER_FILE_SIZE_LIMIT'})
            continue
        data = _read(src)
        total += len(data)
        if total > 24 * 1024 * 1024:
            omitted.append({'path': name, 'reason': 'TOTAL_SOURCE_TEXT_SIZE_LIMIT'})
            continue
        _write(output / 'source_snapshot' / name, data)
        records.append({'path': name, 'bytes': len(data), 'sha256': _sha(data)})
    required = ['tools/COMMON.ps1', 'eweld/code/jeet_portable/common.py', 'eweld/code/jeet_forecast_v1/protocol.py', 'eweld/code/jeet_forecast_v1/data.py', 'eweld/code/jeet_forecast_v1/coordinator.py', 'eweld/code/jeet_forecast_v1/runtime.py', 'eweld/code/jeet_forecast_v1/reuse.py', 'eweld/code/jeet_forecast_v1/evaluation.py', 'eweld/code/jeet_forecast_v1/audit.py', 'eweld/code/jeet_forecast_v1/statistics.py']
    present = {r['path'] for r in records}
    common = next((r for r in records if r['path'] == 'eweld/code/jeet_portable/common.py'), None)
    result = {'status': 'CAPTURED' if set(required).issubset(present) else 'REQUIRED_CURRENT_SOURCE_MISSING', 'files': records, 'missing_required': [x for x in required if x not in present], 'missing_optional_or_context': missing, 'omitted': omitted, 'shared_common_matches_accepted_hash': None if common is None else common['sha256'] == EXPECTED_SHARED_COMMON_SHA256, 'read_scope': 'Explicit source/config/script allowlist; no .env, git config, credentials, raw data, venv, checkpoints or prediction arrays', 'test_prediction_arrays_opened': False}
    _write_json(output / 'SOURCE_COLLECTION_MANIFEST.json', result)
    return result


def _global_candidates(run):
    rows = []
    for model in MODELS:
        for seed in SEEDS:
            job_id = f'{model}_seed{seed}_global_all'
            folder = run / 'jobs' / job_id
            try:
                spec = _json(folder / 'FORECAST_JOB.json')
                summary = _json(folder / 'training_summary.json')
                identity = _json(folder / 'best_state_identity.json')
                complete = (summary.get('status') == 'COMPLETE'
                            and not spec.get('technical_only')
                            and summary.get('fingerprint') == spec.get('fingerprint')
                            and identity.get('fingerprint') == spec.get('fingerprint')
                            and identity.get('sha256') == summary.get('best_state_sha256'))
                best = folder / 'best_state.pt'
                _plain_path(best)
                rows.append({'job_id': job_id, 'model': model, 'seed': seed, 'status': 'CANDIDATE_DEPENDENCY_PROOF_REQUIRED' if complete and best.is_file() else 'RECORDED_COMPLETE_BINARY_MISSING' if complete else 'SOURCE_COMPLETION_NOT_PROVEN', 'source_job_fingerprint': spec.get('fingerprint'), 'recorded_best_sha256': summary.get('best_state_sha256'), 'best_identity_matches_summary': identity.get('sha256') == summary.get('best_state_sha256'), 'best_binary_present': best.is_file(), 'best_binary_rehashed_by_plan': False, 'TRAIN_MONITOR_reconsumed_by_plan': False, 'compatible_K5_target_dependency_identity_issued': False, 'global_reuse_verified': False, 'source_ordered_ids': spec.get('ids'), 'source_data_semantic_identity': spec.get('data_semantic_identity'), 'source_runtime_version_identity': spec.get('runtime_version_identity')})
            except (OSError, ValueError, KeyError) as exc:
                rows.append({'job_id': job_id, 'status': 'SOURCE_EVIDENCE_MISSING', 'reason': type(exc).__name__ + ': ' + str(exc), 'global_reuse_verified': False})
    return rows


def build_plan(root, source_run, membership=None, output_dir=None):
    """Prepare a K5 plan; caller owns the unchanged workspace lock.

    No GPU process inspection, fit, predict, checkpoint mutation or reclustering.
    Writes only output_dir. The caller can collect these outputs with A's result.
    """
    root = _plain_path(root).resolve()
    run = _inside(root, source_run)
    if output_dir is None:
        raise ValueError('An explicit output_dir is required')
    output = _plain_path(output_dir).resolve()
    if output == run or output.is_relative_to(run):
        raise ValueError('K5 plan output cannot be inside the accepted K3 run')
    if output == root or not output.is_relative_to(root / 'eweld/results'):
        raise ValueError('K5 plan output must be a separate directory below eweld/results')
    output.mkdir(parents=True, exist_ok=True)
    contract = _json(run / 'EXECUTION_CONTRACT.json')
    run_status = _json(run / 'RUN_STATUS.json')
    if contract.get('execution_fingerprint') != ACCEPTED_K3 or run_status.get('status') != 'COMPLETE':
        raise ValueError('K5 plan requires the accepted COMPLETE K3 baseline identity')
    sources = _snapshot_sources(root, run, output)
    selection = find_membership(root, contract, membership)
    selected = selection.pop('selected')
    membership_record = selected[0] if selected else None
    if selected:
        _write(output / 'STORED_K5_MEMBERSHIP_AS_RECEIVED.csv', selected[1])
        _write_json(output / 'K5_MEMBERSHIP_PROVENANCE.json', membership_record)
        for index, (name, document) in enumerate(selected[2]):
            # Preserve only the small provenance JSON documents used for evidence.
            if name in membership_record['manifest_binding_documents'] or name in membership_record['matching_identity_documents']:
                _write_json(output / 'membership_context' / f'{index:03d}_{Path(name).name}', document)
    _write_json(output / 'K5_MEMBERSHIP_DISCOVERY.json', selection)
    candidates = _global_candidates(run)
    _write_json(output / 'GLOBAL_REUSE_CANDIDATES.json', {'status': 'CANDIDATES_ONLY_NOT_REUSE_VERIFICATION', 'rows': candidates, 'verified_reuses': 0})
    required_missing = list(sources['missing_required'])
    if selected is None:
        required_missing.append('Stored Spectral K5 seed42 membership CSV plus its manifest and matching preparation/cohort metadata (eweld/results/*cluster*/ or returns/*CLUSTER_COMPARE_RESULT*.zip; alternatively supply -Membership)')
    if sources['shared_common_matches_accepted_hash'] is False:
        required_missing.append('Current jeet_portable/common.py differs from accepted SHA; source compatibility review is required, not automatic replacement')
    model_settings = contract['settings']['models']
    plan = {'schema': 'JEET_EWELD_K5_SUPPLEMENT_PLAN_ONLY_V1', 'generated_at': datetime.now(timezone.utc).isoformat(), 'status': 'PLAN_INPUTS_MISSING' if required_missing else 'PLAN_PREPARED', 'scope': 'PLAN_ONLY; no K5 execution runner in this first diagnostic phase', 'training_runner_implemented': False, 'K5_execution_started': False, 'K3_source_run': str(run), 'K3_execution_fingerprint': ACCEPTED_K3, 'K3_source_payload_modified': False, 'K3_contract_sha256': _sha(_read(run / 'EXECUTION_CONTRACT.json')), 'K5_proposed_area': str(root / 'eweld/results/forecast_spectral_k5_v1'), 'K5_execution_fingerprint': None, 'stored_membership': membership_record, 'membership_discovery_status': selection['status'], 'missing_inputs_for_next_tool_build': required_missing, 'model_settings_copied_exactly_from_current_K3': model_settings, 'K3_full_settings_read_only_reference': contract['settings'], 'fixed_common_settings': {k: contract['settings'][k] for k in ('history', 'horizon', 'origin_stride_hours', 'cutoff_hour', 'unit', 'splits', 'hourly_aggregation', 'primary_window_policy', 'history_presence_fraction', 'target_presence_fraction', 'mask_meaning', 'negative_value_policy', 'zero_value_policy', 'prediction_clipping', 'fixed_lr_schedule', 'sampling_policy', 'calibration')}, 'planned_counts': {'models': 8, 'seeds': list(SEEDS), 'clusters': 5, 'cluster_sizes': list(K5_SIZES), 'Global_states': 24, 'new_local_fits': 360, 'total_neural_states': 384, 'new_fits_if_all_Global_dependencies_verified': 360, 'new_fits_if_Global_reuse_not_possible': 384, 'calibration_cells': 80, 'summary_rows': 64, 'seed_summary_rows': 192, 'cluster_summary_rows': 320, 'common_TEST_customers_expected': 153, 'common_TEST_origins_expected': 51360}, 'Global_reuse': {'candidate_count': len(candidates), 'verified_reuses': 0, 'policy': 'Verify TRAIN/MONITOR values/masks/windows, full ordered156 channels, shape/scaler/model/seed/training policy/runtime and best binary. Separate original generation identity from K5 consumer dependency identity; do not rewrite old fingerprint.', 'source_runner_limitation': 'Current reuse.py requires exact whole scientific job fingerprint; new K5 source/K-specific metadata changes identity. A dependency-proof Global reference/import path must be implemented; no silent import is claimed.', 'local_reuse_allowed': False, 'K3_lambda_reuse_allowed': False}, 'reliability': {'n0': 75, 'TRAIN_n': list(K5_SIZES), 'size_factors': [n/(n+75) for n in K5_SIZES], 'minimum20': 'WARNING_ONLY', 'exclude_cluster18': False, 'calibration_refit_from_own_K5_DEV_predictions': True}, 'planning_hours': {'observed_K3_global_training_wall': 1.131350, 'observed_K3_local_training_wall': 4.863055, 'K5_local_linear_projection': 8.105092, 'additional_Global_if_no_reuse_linear_projection': 1.131350, 'scope': 'Rough training-only planning estimate; excludes inference/calibration/evaluation/export/downtime/crash tails; update using representative new local measurements.'}, 'execution_order': ['Run independent NOFIT diagnosis of accepted K3 (separate action).', 'Use Plan output to bind the saved K5 membership and actual installed source; build a separate K5 runner.', 'Verify per-model Global dependency compatibility and binary content; preserve source lineage.', 'Perform prespecified shape/short technical probe for K5 local channels; do not label smoke as primary completion.', 'Freeze separate K5 execution contract before its new comparison, retaining current K3 cap/alpha/batch/scaler/scheduler.', 'Run all360 new local fits; preserve completions and record failures for Resume.', 'Calibrate80 FT/L2 cells from K5 DEV with actual TRAIN n; do not copy K3 coefficients.', 'Evaluate on identical frozen153 TEST support; retain all coverage/failure rows.', 'Compare K3/K5 paired customer metrics, risk, lambda and cost; retain K3 as accepted baseline.'], 'operational_policy': {'external_GPU_process_inspection': False, 'cross_project_GPU_mutex': False, 'same_workspace_write_lock_required': True, 'actual_VEA_concurrency': 'NOT_MEASURED'}, 'scientific_scope': 'Post-hoc cluster-count/partition sensitivity on already observed2021; not independent dataset or fresh confirmatoryholdout', 'new_fit_count': 0, 'new_predict_count': 0, 'new_cluster_fit_count': 0, 'test_prediction_arrays_opened': False, 'automatic_cap_alpha_n0_grid': False, 'manuscript_structure_latest_master': 'KEPCO main experiment + external validation section + integrated discussion; old manuscript-structure hold is superseded.'}
    plan['proposal_fingerprint'] = _canonical({k: plan[k] for k in ('K3_execution_fingerprint', 'K3_contract_sha256', 'stored_membership', 'model_settings_copied_exactly_from_current_K3', 'fixed_common_settings', 'planned_counts', 'reliability')})
    _write_json(output / 'K5_SUPPLEMENT_PLAN.json', plan)
    lines = ['# Spectral K5 보충 계획 — 이번 단계는 계획만 수행', '', f"상태: **{plan['status']}**. K5 fit/predict/recluster 실행 수는 모두0이다.", '', '## 고정 범위', '', '- 현재 K3 완료 결과를 보존하고 별도 K5 run을 만든다. 이번 proposal fingerprint는 실행 fingerprint가 아니다.', '- 저장 Spectral K5 seed42: 156개, 41/41/36/18/20. 18개 군집은 경고이며 자동 제외하지 않는다.', '- 8모델 × 3seed, Global24 + 새로운 local360 = 총384상태. 총 상태 차이144개만 새로 학습하는 것이 아니다.', '- Global24는 후보이며 아직 재사용 검증0개다. 실제 의존 자료와 best weight 검증 후 reuse 계보를 발행한다.', '- K3 local과 lambda는 K5에 복사하지 않는다. K5 DEV에서80셀을 새로 보정한다.', '- 같은153 TEST 대상·키를 사용하며 실패/누락은 남긴다. K5가 좋아도 K3 주 결과를 사후 교체하지 않는다.', '', '## 현재 입력 확인', '', f"저장 배정 확인: {selection['status']}", f"현재 소스 수집: {sources['status']}; 파일{len(sources['files'])}개", '', '## 필요한 후속 입력 또는 검토', '']
    lines += ['- ' + x for x in required_missing] or ['- 별도 누락 없음. 다만 K5 전용 실행기는 다음 제작 단계이며 아직 이 패키지에 없다.']
    lines += ['', '## 예상 학습 시간', '', 'K3 local 실측4.863055h × 5/3 = K5 local 약8.105092h의 단순 계획치다. 추론·보정·평가·export·대기·미기록 crash tail은 제외하며 실제 시간 보장이 아니다.', '', '## 다음 단계', '', '이 Plan 결과 ZIP에 현재 소스와 K5 배정 근거를 모았다. 별도 K5 runner 제작에 사용하며, 이번 진단 실행이 자동 학습을 시작하지 않는다. GPU 다른 프로세스 검사를 다시 넣지 않고 같은 작업공간 쓰기 lock만 유지한다.', '', '전체 수치 계약·필요 코드 변경·Global 재사용 조건은 K5_SUPPLEMENT_PLAN.json과 실행 도구 ZIP의 K5_SUPPLEMENT_PLAN_KO.md를 참조한다.']
    _write(output / 'K5_PLAN_REPORT_KO.md', '\n'.join(lines) + '\n')
    return plan
