"""PowerShell-facing CPU-only entry point. No model libraries are imported."""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
import sys
import time
import traceback
import uuid

from .common import (assert_no_reparse, atomic_json, load_json, log, require,
                     safe_under, timestamp, utc_now, writer_lock)
from . import coordinator, reporting


class Tee:
    def __init__(self, console, path):
        self.console, self.path = console, Path(path)
        self.stream = self.path.open('a', encoding='utf-8', newline='')
        self.paused = False

    def write(self, value):
        result = self.console.write(value)
        if not self.paused:
            self.stream.write(value)
            self.stream.flush()
        return result

    def flush(self):
        self.console.flush()
        if not self.paused:
            self.stream.flush()

    def isatty(self):
        return False

    @property
    def encoding(self):
        return 'utf-8'

    @contextlib.contextmanager
    def snapshot(self):
        # Export sees stable console bytes. Only archive-progress messages go
        # directly to the live console during this interval; the final receipt
        # preserves pack timing and identity independently.
        self.flush()
        self.stream.close()
        self.paused = True
        try:
            yield
        finally:
            self.stream = self.path.open('a', encoding='utf-8', newline='')
            self.paused = False

    def close(self):
        self.stream.close()


def _failure_state(root, command, error):
    """Record a failed current invocation without relabeling a prior success."""
    try:
        run = reporting.selected_run(root)
    except Exception:
        return None
    if run is None:
        return None
    status = load_json(run / 'RUN_STATUS.json')
    if command['action'] in ('Run', 'Resume') and status.get('status') == 'RUNNING' and status.get('at', '') >= command['started_at']:
        atomic_json(run / 'RUN_STATUS.json', {**status,
                    'status': 'INTERRUPTED' if error['error_type'] == 'KeyboardInterrupt' else 'FAILED',
                    'at': utc_now(), 'error': error,
                    'completed_analysis_units_preserved': True,
                    'next_action': 'Resume after resolving the recorded problem'})
    return run


def _invoke(root, authority, action, destination, command_dir, tee):
    started = time.perf_counter()
    command = {'schema': 'JEET_SIZE1_COMMAND_V1', 'action': action, 'started_at': utc_now(),
               'root': str(root), 'authority': str(authority), 'python_executable': sys.executable,
               'new_training': 0, 'new_forward': 0, 'gpu_process_check': False,
               'exclusive_gpu_mutex': False, 'namespace_writer_lock': True}
    atomic_json(command_dir / 'REQUEST.json', command)
    run = None
    receipt = None
    exit_code = 1
    error = None
    try:
        log('START ' + action + ' | CPU saved-prediction analysis | Root=' + str(root))
        if action in ('Check', 'Run', 'Resume', 'PackTransfer'):
            runtime = coordinator.runtime_check()
            atomic_json(command_dir / 'RUNTIME.json', runtime)
        if action == 'Check':
            run, report = coordinator.check(root, authority, runtime)
            atomic_json(command_dir / 'CHECK_REPORT.json', report)
            exit_code = 0
        elif action in ('Run', 'Resume'):
            run, report = coordinator.execute(root, authority, runtime, action)
            exit_code = 0 if report['status'] == 'COMPLETE' else 2
            atomic_json(command_dir / 'ANALYSIS_RETURN.json', report)
            atomic_json(command_dir / 'BEFORE_COLLECT.json', {**command, 'status': report['status'],
                        'analysis_exit_code': exit_code, 'at': utc_now()})
            with tee.snapshot():
                receipt = reporting.collect(root, run)
            if receipt['scientific_status'] != 'ANALYSIS_REPORTED_COMPLETE' and exit_code == 0:
                exit_code = 2
        elif action == 'Collect':
            with tee.snapshot():
                receipt = reporting.collect(root)
            exit_code = 2 if receipt['scientific_status'] == 'ARTIFACT_REVIEW_REQUIRED' else 0
        elif action == 'PackTransfer':
            with tee.snapshot():
                receipt = reporting.pack_transfer(root, authority, destination)
            exit_code = 0
        else:
            raise ValueError('Unknown action: ' + action)
    except (Exception, KeyboardInterrupt) as exc:
        exit_code = 130 if isinstance(exc, KeyboardInterrupt) else 1
        error = {'error_type': type(exc).__name__, 'error': str(exc),
                 'traceback': traceback.format_exc(), 'at': utc_now(),
                 'completed_states_preserved': True,
                 'new_training_or_forward_started': False}
        log('FAILED ' + action + ': ' + error['error_type'] + ': ' + error['error'])
        atomic_json(command_dir / 'FAILURE.json', {**command, **error})
        with contextlib.suppress(Exception):
            run = _failure_state(root, command, error)
        # A failed export must not recursively invoke itself. Other actions
        # attempt a complete diagnostic return without hiding the original code.
        if action != 'Collect':
            try:
                with tee.snapshot():
                    receipt = reporting.collect(root, run, command_error=error, choose_latest=False)
            except Exception as export_error:
                atomic_json(command_dir / 'COLLECT_FAILURE.json', {
                    'error_type': type(export_error).__name__, 'error': str(export_error),
                    'traceback': traceback.format_exc(), 'original_error': error})
                log('Diagnostic Collect also failed: ' + str(export_error))
    finally:
        finish = {**command, 'status': 'FINISHED' if error is None else 'FAILED',
                  'finished_at': utc_now(), 'final_exit_code': exit_code,
                  'wall_seconds': time.perf_counter() - started,
                  'error': error, 'receipt': receipt,
                  'result_zip_is_not_a_training_resume_bundle': True}
        atomic_json(command_dir / 'COMMAND_FINISH.json', finish)
        if receipt is not None:
            log('RETURN ' + json.dumps(receipt, ensure_ascii=False, sort_keys=True))
        log('EWELD SIZE FACTOR NO-FIT ' + action + ' exit=' + str(exit_code))
    return exit_code


def main(argv=None):
    parser = argparse.ArgumentParser(description='EWELD fixed-prediction size-factor-one no-fit analysis')
    parser.add_argument('--root', required=True)
    parser.add_argument('--authority', required=True)
    parser.add_argument('--action', required=True, choices=('Check', 'Run', 'Resume', 'Collect', 'PackTransfer'))
    parser.add_argument('--destination')
    args = parser.parse_args(argv)
    root, authority = Path(args.root).absolute(), Path(args.authority).absolute()
    tee = None
    original_stdout, original_stderr = sys.stdout, sys.stderr
    try:
        require(root.is_dir(), 'Workspace root is absent: ' + str(root))
        assert_no_reparse(root)
        assert_no_reparse(authority)
        require(args.destination is None or args.action == 'PackTransfer', '--destination is only for PackTransfer.')
        namespace = safe_under(root, coordinator.NS_RELATIVE)
        namespace.mkdir(parents=True, exist_ok=True)
        with writer_lock(namespace / '.writer.lock'):
            command_dir = namespace / 'commands' / (timestamp() + '_' + uuid.uuid4().hex[:8])
            command_dir.mkdir(parents=True, exist_ok=False)
            tee = Tee(original_stdout, command_dir / 'CONSOLE.txt')
            sys.stdout = sys.stderr = tee
            return _invoke(root, authority, args.action, args.destination, command_dir, tee)
    except (Exception, KeyboardInterrupt) as exc:
        code = 130 if isinstance(exc, KeyboardInterrupt) else 1
        # The PowerShell wrapper records its own bootstrap evidence even when
        # the Python namespace is unwritable or already owned by another writer.
        print('No-fit launcher failure: ' + type(exc).__name__ + ': ' + str(exc), file=original_stderr, flush=True)
        return code
    finally:
        sys.stdout, sys.stderr = original_stdout, original_stderr
        if tee is not None:
            tee.close()


if __name__ == '__main__':
    raise SystemExit(main())
