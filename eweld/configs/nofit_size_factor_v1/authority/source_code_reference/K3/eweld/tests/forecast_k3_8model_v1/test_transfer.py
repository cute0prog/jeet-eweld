"""Small filesystem fixtures, not raw EWELD or model experiments."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import shutil
import stat
import tempfile
import unittest
from unittest import mock
import zipfile

from jeet_forecast_v1.transfer import TransferError, pack_transfer, verify_transfer, restore_transfer
from jeet_forecast_v1.protocol import canonical_digest, default_settings, validate_settings


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.root = self.base / 'jeet_eweld'
        self.root.mkdir()
        self.prep_relative = 'eweld/cache/preparation/abc123/preparation'
        self.run_relative = 'eweld/results/forecast_k3_8model_v1/runs/main_v1_abc'
        self.tech_relative = 'eweld/results/forecast_k3_8model_v1/technical/main_v1_xyz'
        self.run_dir = self.root / self.run_relative
        self.write('.local/CURRENT_PREPARATION.json', json.dumps({
            'preparation_relative_path':self.prep_relative,
            'preparation_fingerprint':'prep-test',
            'cohort_fingerprint':'cohort-test',
            'partition_fingerprint':'partition-test',
            'portable_preparation_fingerprint':'portable-test',
        }))
        self.write('.local/FORECAST_K3_8MODEL_CURRENT.json', json.dumps({'run_relative_path':self.run_relative}))
        self.write(self.run_relative+'/jobs/model/checkpoints/best.ckpt', 'opaque checkpoint bytes')
        self.write(self.run_relative+'/jobs/model/COMPLETE.json', '{"status":"COMPLETE"}')
        self.write(self.run_relative+'/predictions/test/part.npz', 'opaque test prediction bytes')
        self.write(self.prep_relative+'/hourly/U11.parquet', 'opaque hourly cache')
        self.write(self.prep_relative+'/windows/test/U11.npz', 'opaque test windows')
        self.write(self.tech_relative+'/SHAPE_REPORT.json', '{"technical_only":true}')
        self.write('eweld/code/jeet_forecast_v1/__init__.py', '')
        self.write('eweld/code/jeet_portable/common.py', '# exact frozen shared source\n')
        self.write('eweld/scripts/15_FORECAST_K3_8MODEL.ps1', '# fixture')
        self.write('eweld/configs/forecast_k3_8model_v1/EXECUTION_CONTRACT_TEMPLATE.json', json.dumps(default_settings()))
        self.write('eweld/environment/requirements.lock.txt', 'numpy==1.26.4')
        self.write('tools/COMMON.ps1', '# fixture')
        self.write('.gitignore', '/inputs/')
        self.write('README_KO.md', '# fixture')
        # Deliberate unrelated files must not travel.
        for n in ['inputs/EWELD/raw.csv','eweld/inputs/EWELD.zip','eweld/cache/input_archive/normalized.zip',
                  'eweld/.venv_paper310/Lib/site-packages/test.py', '.git/HEAD', '.local/machine.json',
                  'eweld/results/old_b3/private.ckpt', 'vea/results/test.csv',
                  'eweld/code/__pycache__/module.pyc', self.run_relative+'/unused.tmp']:
            self.write(n, 'EXCLUDED')
        self.freeze_fixture()

    def tearDown(self):
        self.temp.cleanup()

    def write(self, relative, text):
        path = self.root/relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')

    def freeze_fixture(self, override=None):
        def identity(relative):
            content = (self.root/relative).read_bytes()
            return {'sha256':hashlib.sha256(content).hexdigest(),'bytes':len(content)}
        source = {
            'files':[{'path':'__init__.py',**identity('eweld/code/jeet_forecast_v1/__init__.py')}],
            'shared_operational_source':{'jeet_portable/common.py':identity('eweld/code/jeet_portable/common.py')},
        }
        source['fingerprint'] = canonical_digest(source)
        pointer = json.loads((self.root/'.local/CURRENT_PREPARATION.json').read_text())
        preparation = {k:pointer[k] for k in ('preparation_fingerprint','cohort_fingerprint','partition_fingerprint','portable_preparation_fingerprint')}
        settings = validate_settings(override or default_settings())
        if override is not None:
            self.write('.local/FORECAST_K3_8MODEL_SETTINGS_main_v1.json',json.dumps(override))
        contract = {
            'schema':'JEET_EWELD8_FROZEN_EXECUTION_V1','status':'FROZEN_BEFORE_TEST',
            'revision':'main_v1','run_relative_path':self.run_relative,
            'execution_fingerprint':'a'*64,'technical_evidence_relative_path':self.tech_relative,
            'source':source,'preparation_identity':preparation,
            'draft_fingerprint':canonical_digest({'settings':settings,'source':source,'preparation_identity':preparation}),
        }
        self.write(self.run_relative+'/EXECUTION_CONTRACT.json',json.dumps(contract))
        frozen = {k:contract[k] for k in ('revision','run_relative_path','execution_fingerprint','technical_evidence_relative_path')}
        frozen['contract_sha256'] = identity(self.run_relative+'/EXECUTION_CONTRACT.json')['sha256']
        self.frozen_relative = 'eweld/results/forecast_k3_8model_v1/FROZEN_main_v1.json'
        self.write(self.frozen_relative,json.dumps(frozen))

    def pack(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return pack_transfer(self.root, self.run_dir, self.base/'transfer')

    def verify(self, bundle, destination=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return verify_transfer(bundle, destination)

    def test_roundtrip_exact_selected_files_and_no_extraction(self):
        result = self.pack()
        bundle = Path(result['bundle_path'])
        self.assertEqual(result['status'], 'PACKED_AND_VERIFIED')
        verified = self.verify(bundle)
        self.assertEqual(verified['status'], 'PASS')
        self.assertTrue(verified['sidecar_verified'])
        self.assertEqual(verified['run_relative_path'], self.run_relative)
        with zipfile.ZipFile(bundle) as archive:
            payload = [n for n in archive.namelist() if n.startswith('repository/')]
            self.assertIn('repository/'+self.prep_relative+'/windows/test/U11.npz', payload)
            self.assertIn('repository/'+self.run_relative+'/predictions/test/part.npz', payload)
            self.assertIn('repository/'+self.tech_relative+'/SHAPE_REPORT.json', payload)
            self.assertIn('repository/.local/CURRENT_PREPARATION.json', payload)
            self.assertIn('repository/.local/FORECAST_K3_8MODEL_CURRENT.json', payload)
            self.assertIn('repository/'+self.frozen_relative, payload)
            self.assertIn('repository/eweld/code/jeet_portable/common.py',payload)
            self.assertEqual(verified['frozen_revision_pointer_relative_path'],self.frozen_relative)
            self.assertTrue(verified['frozen_source_and_draft_identity_verified'])
            self.assertFalse(any('input_archive' in n or '/.venv' in n or '/.git/' in n or '/vea/' in n or '/old_b3/' in n or n.endswith('machine.json') or n.endswith('.tmp') for n in payload))
            for name in payload:
                self.assertEqual(archive.read(name), (self.root/name[len('repository/'):]).read_bytes())
        receiving = self.base/'receiving'
        checked = self.verify(bundle, receiving)
        self.assertEqual(checked['destination_missing_files'], result['file_count'])
        self.assertEqual(checked['files_extracted_or_overwritten'], 0)
        self.assertFalse(receiving.exists())

    def test_existing_destination_conflict_is_preserved(self):
        result = self.pack()
        receiving = self.base/'receiving'
        receiving.mkdir()
        conflict = receiving/'README_KO.md'
        conflict.write_text('do not replace')
        with self.assertRaisesRegex(TransferError, 'Receiving file conflict'):
            self.verify(Path(result['bundle_path']), receiving)
        self.assertEqual(conflict.read_text(), 'do not replace')
        self.assertEqual(sorted(p.name for p in receiving.iterdir()), ['README_KO.md'])

    def test_modified_payload_rejected(self):
        original = Path(self.pack()['bundle_path'])
        altered = self.base/'altered.zip'
        with zipfile.ZipFile(original) as source, zipfile.ZipFile(altered, 'x') as target:
            for info in source.infolist():
                data=source.read(info)
                if info.filename.endswith('/best.ckpt'):
                    data = b'X' + data[1:]
                target.writestr(info, data)
        with self.assertRaisesRegex(TransferError, 'payload hash mismatch'):
            self.verify(altered)

    def test_unsafe_name_and_symlink_rejected(self):
        original = Path(self.pack()['bundle_path'])
        for name, link in [('repository/../escape.txt', False), ('repository/eweld/code/link.py', True)]:
            altered = self.base/('link.zip' if link else 'unsafe.zip')
            shutil.copyfile(original, altered)
            with zipfile.ZipFile(altered, 'a') as target:
                info = zipfile.ZipInfo(name)
                if link:
                    info.create_system = 3
                    info.external_attr = (stat.S_IFLNK | 0o777) << 16
                target.writestr(info, b'../../outside')
            with self.assertRaises(TransferError):
                self.verify(altered)

    def test_case_collision_and_wrong_sidecar_rejected(self):
        original = Path(self.pack()['bundle_path'])
        altered = self.base/'case_collision.zip'
        shutil.copyfile(original, altered)
        with zipfile.ZipFile(altered, 'a') as target:
            target.writestr('repository/README_ko.md', b'collision')
        with self.assertRaisesRegex(TransferError, 'case-colliding'):
            self.verify(altered)
        original.with_name(original.name+'.sha256').write_text('0'*64+'  '+original.name+'\n')
        with self.assertRaisesRegex(TransferError, 'SHA256 sidecar'):
            self.verify(original)

    def test_pack_refuses_destination_inside_workspace(self):
        with self.assertRaisesRegex(TransferError, 'disjoint'):
            pack_transfer(self.root, self.run_dir, self.root/'transfer')

    def test_optional_pointer_to_other_run_is_not_restored(self):
        self.write('.local/FORECAST_K3_8MODEL_CURRENT.json', json.dumps({'run_relative_path':self.run_relative+'_other'}))
        result=self.pack()
        self.assertEqual(result['current_forecast_pointer_policy'], 'EXCLUDED_POINTER_TO_A_DIFFERENT_RUN')
        with zipfile.ZipFile(result['bundle_path']) as archive:
            self.assertNotIn('repository/.local/FORECAST_K3_8MODEL_CURRENT.json', archive.namelist())

    def test_wrong_frozen_pointer_hash_and_source_bytes_are_rejected_before_pack(self):
        path = self.root/self.frozen_relative
        old = path.read_text()
        wrong = json.loads(old)
        wrong['contract_sha256'] = '0'*64
        path.write_text(json.dumps(wrong))
        with self.assertRaisesRegex(TransferError,'FROZEN revision pointer'):
            self.pack()
        path.write_text(old)
        self.write('eweld/code/jeet_portable/common.py','# differing shared source')
        with self.assertRaisesRegex(TransferError,'shared operational source differs'):
            self.pack()

    def test_exact_revision_settings_override_is_packed_and_reconstructs_draft(self):
        self.freeze_fixture(override={'cpu_threads':2})
        self.write('.local/FORECAST_K3_8MODEL_SETTINGS_other_revision.json','{}')
        result = self.pack()
        self.assertEqual(result['revision_settings_override_relative_path'],'.local/FORECAST_K3_8MODEL_SETTINGS_main_v1.json')
        with zipfile.ZipFile(result['bundle_path']) as archive:
            self.assertIn('repository/.local/FORECAST_K3_8MODEL_SETTINGS_main_v1.json',archive.namelist())
            self.assertNotIn('repository/.local/FORECAST_K3_8MODEL_SETTINGS_other_revision.json',archive.namelist())
        (self.root/'.local/FORECAST_K3_8MODEL_SETTINGS_main_v1.json').unlink()
        with self.assertRaisesRegex(TransferError,'reconstruct the frozen draft'):
            self.pack()

    def test_add_only_restore_missing_then_identical_reuse(self):
        bundle=Path(self.pack()['bundle_path'])
        receiving=self.base/'receiving'
        with contextlib.redirect_stdout(io.StringIO()):
            first=restore_transfer(bundle,receiving)
            second=restore_transfer(bundle,receiving)
        self.assertEqual(first['status'],'RESTORED_AND_VERIFIED')
        self.assertEqual(first['files_created'],first['file_count'])
        self.assertEqual(first['files_reused'],0)
        self.assertEqual(second['files_created'],0)
        self.assertEqual(second['files_reused'],first['file_count'])
        self.assertEqual(second['files_overwritten'],0)
        self.assertTrue((receiving/self.frozen_relative).is_file())
        self.assertTrue(Path(first['receipt_path']).is_file())
        self.assertFalse((receiving/'eweld/.venv_paper310').exists())
        self.assertFalse((receiving/'.git').exists())
        self.assertFalse(list(self.base.glob('JEET_EWELD_RESTORE_STAGE_*')))
        verified=self.verify(bundle,receiving)
        self.assertEqual(verified['destination_missing_files'],0)
        self.assertEqual(verified['destination_existing_identical_files'],first['file_count'])

    def test_restore_conflict_rejected_before_any_destination_mutation(self):
        bundle=Path(self.pack()['bundle_path'])
        receiving=self.base/'receiving'
        receiving.mkdir()
        (receiving/'README_KO.md').write_text('existing different user file')
        snapshot={p.relative_to(receiving).as_posix():p.read_bytes() for p in receiving.rglob('*') if p.is_file()}
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(TransferError,'Receiving file conflict'):
            restore_transfer(bundle,receiving)
        current={p.relative_to(receiving).as_posix():p.read_bytes() for p in receiving.rglob('*') if p.is_file()}
        self.assertEqual(current,snapshot)
        self.assertFalse((receiving/'.local').exists())
        self.assertFalse(list(self.base.glob('JEET_EWELD_RESTORE_STAGE_*')))

    def test_restore_mid_commit_failure_rolls_back_only_own_new_payload(self):
        import jeet_forecast_v1.transfer as module
        bundle=Path(self.pack()['bundle_path'])
        receiving=self.base/'receiving'
        receiving.mkdir()
        retained=receiving/'retain_unrelated.txt'
        retained.write_text('existing user file')
        original=module._publish_absent
        calls=[]
        def fail_second(source,target):
            calls.append(str(target))
            if len(calls)==2:
                raise PermissionError('synthetic file scanner denial')
            return original(source,target)
        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(module,'_publish_absent',side_effect=fail_second):
            with self.assertRaisesRegex(PermissionError,'synthetic'):
                restore_transfer(bundle,receiving)
        self.assertEqual(retained.read_text(),'existing user file')
        with zipfile.ZipFile(bundle) as archive:
            for name in archive.namelist():
                if name.startswith('repository/'):
                    self.assertFalse((receiving/name[len('repository/'):]).exists(),name)
        receipts=list((receiving/'.local/transfer_restore').glob('RESTORE_*.json'))
        self.assertEqual(len(receipts),1)
        self.assertEqual(json.loads(receipts[0].read_text())['status'],'FAILED')


if __name__ == '__main__':
    unittest.main()
