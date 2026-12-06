"""Operational fixtures: add-only deployment, bounded I/O, and portable lineage.

These fixtures use small opaque binary payloads, not CUDA models or real EWELD
forecasts. Native Windows parser/exit tests are performed by the PS launchers on
that host; the static contract below does not claim to replace those tests.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import zipfile

import tempfile
import unittest
from unittest.mock import patch

from jeet_forecast_k5_v1 import transfer
from jeet_forecast_k5_v1.protocol import canonical_digest, default_settings, validate_settings


@contextlib.contextmanager
def _raises(exception, match=None):
    case=unittest.TestCase()
    with case.assertRaisesRegex(exception,match) if match else case.assertRaises(exception):
        yield


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, bytes):
        path.write_bytes(value)
    else:
        path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True) + '\n', encoding='utf-8')
    return {'sha256':hashlib.sha256(path.read_bytes()).hexdigest(), 'bytes':path.stat().st_size}


def _installer_module():
    # This installer fixture runs in the downloaded package before installation.
    # Installed SelfTest skips only this package-local deployment fixture.
    origin = Path(__file__).resolve()
    package = next((p for p in origin.parents if (p/'install_payload.py').is_file()), None)
    if package is None:
        raise unittest.SkipTest('Package installer fixture: run from the downloaded tool package; installed tests cover transfer.')
    spec = importlib.util.spec_from_file_location('k5_fixture_installer', package/'install_payload.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _install_package(tmp_path):
    package=tmp_path/'package'
    rows=[]
    for relative,data in [('eweld/code/jeet_forecast_k5_v1/new.py',b'# new code\n'),
                          ('eweld/configs/forecast_spectral_k5_v1/fixture.json',b'{}\n')]:
        rows.append({'path':relative,**_save(package/'payload'/relative,data)})
    _save(package/'PACKAGE_PAYLOAD_MANIFEST.json',{'files':rows})
    return package,rows


def _case_installer_add_only_idempotent_and_legacy_preserved(tmp_path):
    installer=_installer_module()
    package,rows=_install_package(tmp_path)
    root=tmp_path/'workspace';root.mkdir()
    guards={
        'inputs/EWELD/U1.csv':b'original raw\n',
        'eweld/cache/preparation/old/preparation/values.npy':b'old-cache',
        'eweld/code/jeet_forecast_v1/runtime.py':b'original-runtime',
        '.local/FORECAST_K3_8MODEL_CURRENT.json':b'{"old":true}\n',
        'eweld/results/forecast_k3_8model_v1/runs/old/COMPLETE.json':b'{"COMPLETE":true}\n',
    }
    for name,content in guards.items():_save(root/name,content)
    calls=[]
    @contextlib.contextmanager
    def lock(target):
        assert target==root
        calls.append('acquire')
        try:yield
        finally:calls.append('release')
    first=installer.install_payload(root,package,lock_factory=lock)
    assert first['status']=='INSTALLED_ADD_ONLY' and len(first['added'])==2
    assert calls==['acquire','release']
    second=installer.install_payload(root,package,lock_factory=lock)
    assert second['added']==[] and len(second['identical_reused'])==2
    for name,content in guards.items():assert (root/name).read_bytes()==content
    assert not (root/'.git').exists()


def _case_installer_all_conflicts_and_hashes_checked_before_write(tmp_path):
    installer=_installer_module()
    package,rows=_install_package(tmp_path)
    root=tmp_path/'workspace';root.mkdir()
    later=root/rows[1]['path'];_save(later,b'keep existing')
    with _raises(installer.InstallError,match='add-only conflict'):
        installer.install_payload(root,package,lock_factory=lambda root:contextlib.nullcontext())
    assert not (root/rows[0]['path']).exists() and later.read_bytes()==b'keep existing'
    later.unlink()
    (package/'payload'/rows[1]['path']).write_bytes(b'package corruption')
    with _raises(installer.InstallError,match='hash/size mismatch'):
        installer.install_payload(root,package,lock_factory=lambda root:contextlib.nullcontext())
    assert not (root/rows[0]['path']).exists()


def _case_installer_rejects_source_scope_escape(tmp_path):
    installer=_installer_module()
    package,rows=_install_package(tmp_path)
    raw='inputs/EWELD/U999.csv'
    rows.append({'path':raw,**_save(package/'payload'/raw,b'raw')})
    _save(package/'PACKAGE_PAYLOAD_MANIFEST.json',{'files':rows})
    with _raises(installer.InstallError,match='allowlist'):
        installer.load_manifest(package)


def _case_bounded_retry_releases_and_preserves_nonsharing_errors():
    counter={'n':0}
    def transient():
        counter['n']+=1
        if counter['n']<3:raise PermissionError('file scanner holds handle')
        return 'ready'
    assert transfer._retry_sharing(transient)=='ready' and counter['n']==3
    counter['n']=0
    def denied():
        counter['n']+=1
        raise PermissionError('persistent sharing denial')
    with _raises(PermissionError):transfer._retry_sharing(denied)
    assert counter['n']==8
    counter['n']=0
    def other():
        counter['n']+=1
        raise FileExistsError('no overwrite')
    with _raises(FileExistsError):transfer._retry_sharing(other)
    assert counter['n']==1


def _portable_fixture(tmp_path):
    root=tmp_path/'source';root.mkdir()
    k3=transfer.K3_RUN_PREFIX+'accepted_fixture'
    k5=transfer.RUN_PREFIX+'main_v1_fixture'
    prep=transfer.PREP_PREFIX+'fixture/preparation'
    _save(root/prep/'opaque_train.npy',b'cached train bytes')
    _save(root/prep/'opaque_test.npy',b'opaque test bytes; not interpreted')
    preparation={k:'id_'+k for k in ('preparation_fingerprint','cohort_fingerprint','partition_fingerprint','portable_preparation_fingerprint')}
    _save(root/transfer.POINTER_PREP,dict(preparation,preparation_relative_path=prep))
    k3_source_file=_save(root/'eweld/code/jeet_forecast_v1/runtime.py',b'# creator runtime fixture\n')
    k3_contract={'schema':'JEET_EWELD8_FROZEN_EXECUTION_V1','status':'FROZEN_BEFORE_TEST',
        'execution_fingerprint':canonical_digest('accepted K3 run'),
        'source':{'files':[{'path':'runtime.py',**k3_source_file}]}}
    contract_identity=_save(root/k3/'EXECUTION_CONTRACT.json',k3_contract)
    audit_identity=_save(root/k3/'EXECUTION_AUDIT.json',{'status':'PASS'})
    reference={'run_relative_path':k3,'execution_fingerprint':k3_contract['execution_fingerprint'],
        'expected_contract_sha256':contract_identity['sha256'],'contract_sha256':contract_identity['sha256'],
        'expected_audit_sha256':audit_identity['sha256']}
    _save(root/transfer.K5_CONFIG/'K3_BASELINE_REFERENCE.json',reference)
    for job_id in transfer._global_job_ids():
        job_dir=root/k3/'jobs'/job_id
        fingerprint=canonical_digest(job_id)
        best=_save(job_dir/'best_state.pt',('OPAQUE CREATOR WEIGHTS '+job_id).encode())
        _save(job_dir/'FORECAST_JOB.json',{'fingerprint':fingerprint,'job_id':job_id})
        _save(job_dir/'training_summary.json',{'fingerprint':fingerprint,'status':'COMPLETE','best_state_sha256':best['sha256']})
        for name in transfer.GLOBAL_REQUIRED:
            if not (job_dir/name).exists():_save(job_dir/name,{'original_creator':fingerprint})
    for name in transfer.K3_EVALUATION_REQUIRED:
        _save(root/k3/'evaluation'/name,{} if name.endswith('.json') else b'fixture_column\nfixture_value\n')
    files={}
    for number in range(1,154):
        customer=f'U{number}'; name=customer+'.npz'
        identity=_save(root/k3/transfer.K3_TEST_REFERENCE/name,('OPAQUE '+customer).encode())
        files[customer]={'relative_path':name,**identity}
    _save(root/k3/transfer.K3_TEST_REFERENCE/'PREDICTION_BANK.json',{'status':'COMPLETE','role':'test','files':files})
    # Deliberately present but outside the selected dependency scope.
    _save(root/k3/'jobs/dlinear_seed42_scratch_c0/best_state.pt',b'DO NOT PACK K3 LOCAL')
    _save(root/'inputs/EWELD/U1.csv',b'DO NOT PACK RAW')
    _save(root/'.local/FORECAST_K3_8MODEL_CURRENT.json',b'DO NOT PACK OLD POINTER')
    _save(root/transfer.POINTER_RUN,{'run_relative_path':k5})
    shared=_save(root/'eweld/code/jeet_portable/common.py',b'# shared operation fixture\n')
    module=_save(root/'eweld/code/jeet_forecast_k5_v1/fixture.py',b'# K5 consumer source fixture\n')
    source={'files':[{'path':'fixture.py',**module}],'shared_operational_source':{'jeet_portable/common.py':shared}}
    source['fingerprint']=canonical_digest(source)
    membership_file=transfer.K5_CONFIG+'STORED_K5_MEMBERSHIP.csv'
    membership_sha=_save(root/membership_file,b'opaque frozen membership fixture\n')['sha256']
    membership={'config_relative_path':membership_file,'csv_sha256':membership_sha}
    settings=validate_settings(default_settings())
    _save(root/transfer.K5_CONFIG/'EXECUTION_CONTRACT_TEMPLATE.json',settings)
    frozen={'schema':'JEET_EWELD_K5_FROZEN_EXECUTION_V1','status':'FROZEN_BEFORE_TEST',
        'revision':'main_v1','run_relative_path':k5,'technical_evidence_relative_path':None,
        'execution_fingerprint':canonical_digest('K5 consumer'), 'source':source,'settings':settings,
        'preparation_identity':preparation,'k5_membership':membership,'global_dependency_source_reference':reference}
    frozen['draft_fingerprint']=canonical_digest({'settings':settings,'source':source,'preparation_identity':preparation,'k5_membership':membership})
    frozen_identity=_save(root/k5/'EXECUTION_CONTRACT.json',frozen)
    _save(root/(transfer.AREA_PREFIX+'FROZEN_main_v1.json'),{'revision':'main_v1','run_relative_path':k5,
        'technical_evidence_relative_path':None,'execution_fingerprint':frozen['execution_fingerprint'],'contract_sha256':frozen_identity['sha256']})
    imported=root/k5/'jobs/dlinear_seed42_global_all'
    creator=canonical_digest('dlinear_seed42_global_all')
    _save(imported/'FORECAST_JOB.json',{'fingerprint':creator})
    proof={'generation_fingerprint':creator,'consumer_fingerprint':canonical_digest('K5 job'),'status':'IMPORTED_VERIFIED'}
    _save(imported/'GLOBAL_DEPENDENCY_PROOF.json',proof)
    _save(imported/'GENERATION_TRAINING_SUMMARY.json',{'fingerprint':creator,'fit_seconds':9.0})
    _save(root/k5/'jobs/nhits_seed777_l2sp_c4/last_checkpoint.pt',b'INCOMPLETE K5 TRUE RESUME PAYLOAD')
    return root,k3,k5,proof


def _case_transfer_roundtrip_keeps_creator_consumer_and_resume_bytes(tmp_path):
    root,k3,k5,proof=_portable_fixture(tmp_path)
    destination=tmp_path/'portable'
    packed=transfer.pack_transfer(root,root/k5,tmp_path/'bundles')
    assert packed['status']=='PACKED_AND_VERIFIED'
    with zipfile.ZipFile(packed['bundle_path']) as z:
        names=set(z.namelist())
        assert 'repository/'+k3+'/jobs/dlinear_seed42_global_all/best_state.pt' in names
        assert not any('/scratch_c0/' in name for name in names)
        assert 'repository/.local/FORECAST_K3_8MODEL_CURRENT.json' not in names
        assert not any('/inputs/' in name for name in names)
        assert len([n for n in names if n.startswith('repository/'+k3+'/jobs/') and n.endswith('/best_state.pt')])==24
    restored=transfer.restore_transfer(Path(packed['bundle_path']),destination)
    assert restored['status']=='RESTORED_AND_VERIFIED' and restored['files_overwritten']==0
    assert json.loads((destination/k5/'jobs/dlinear_seed42_global_all/GLOBAL_DEPENDENCY_PROOF.json').read_text())==proof
    assert (destination/k5/'jobs/nhits_seed777_l2sp_c4/last_checkpoint.pt').read_bytes()==b'INCOMPLETE K5 TRUE RESUME PAYLOAD'
    assert (destination/k3/'EXECUTION_CONTRACT.json').read_bytes()==(root/k3/'EXECUTION_CONTRACT.json').read_bytes()
    again=transfer.restore_transfer(Path(packed['bundle_path']),destination)
    assert again['files_created']==0 and again['files_reused']==again['file_count']


def _case_transfer_rejects_existing_conflict_before_restore(tmp_path):
    root,k3,k5,_=_portable_fixture(tmp_path)
    packed=transfer.pack_transfer(root,root/k5,tmp_path/'bundles')
    destination=tmp_path/'portable';destination.mkdir()
    conflict=destination/k3/'EXECUTION_CONTRACT.json';_save(conflict,b'KEEP OFFICE CREATOR')
    with _raises(transfer.TransferError,match='Receiving file conflict'):
        transfer.restore_transfer(Path(packed['bundle_path']),destination)
    assert conflict.read_bytes()==b'KEEP OFFICE CREATOR'
    assert not (destination/k5).exists()


def _case_transfer_rejects_missing_creator_or_changed_exact_test_reference(tmp_path):
    root,k3,k5,_=_portable_fixture(tmp_path)
    required=root/k3/'jobs/tide_seed123_global_all/best_state.pt'
    backup=required.read_bytes();required.unlink()
    with _raises(transfer.TransferError,match='dependency is missing'):
        transfer.pack_transfer(root,root/k5,tmp_path/'bundles')
    required.write_bytes(backup)
    (root/k3/transfer.K3_TEST_REFERENCE/'U153.npz').write_bytes(b'changed target reference')
    with _raises(transfer.TransferError,match='TEST key/target reference bytes differ'):
        transfer.pack_transfer(root,root/k5,tmp_path/'bundles')
    assert not list((tmp_path/'bundles').glob('*.zip')) if (tmp_path/'bundles').exists() else True


def _case_windows_launcher_action_and_exit_contract_static():
    script=Path(__file__).resolve().parents[2]/'scripts/K5_FORECAST.ps1'
    text=script.read_text(encoding='utf-8-sig')
    for fragment in ("Plan='inspect'","Validate='validate'","Run='run_all'","Resume='resume'","Collect='export'",
                     "PackTransfer='pack_transfer'","VerifyTransfer='verify_transfer'","RestoreTransfer='restore_transfer'",
                     "SelfTest='selftest'","Shape='shape'","Smoke='smoke'","Freeze='freeze'","TrainDev='train_dev'",
                     "Calibrate='calibrate'","Evaluate='evaluate'","Status='status'"):
        assert fragment in text
    assert 'exit ([int]$exitCode)' in text
    assert "$report.python_exit_code=[int]$exitCode" in text
    assert "$report.status='PARTIAL'" in text
    assert 'nvidia-smi' not in text and 'gpu_lease(' not in text and 'new-object system.threading.mutex' not in text.lower()


class TestK5Operations(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)

    def test_add_only_install_and_legacy_preservation(self):
        _case_installer_add_only_idempotent_and_legacy_preserved(self.root)

    def test_installer_prevalidates_all_conflicts_and_hashes(self):
        _case_installer_all_conflicts_and_hashes_checked_before_write(self.root)

    def test_installer_rejects_raw_scope(self):
        _case_installer_rejects_source_scope_escape(self.root)

    def test_bounded_sharing_retry(self):
        with patch.object(transfer.time,'sleep',lambda _:None):
            _case_bounded_retry_releases_and_preserves_nonsharing_errors()

    def test_portable_roundtrip_and_idempotent_restore(self):
        _case_transfer_roundtrip_keeps_creator_consumer_and_resume_bytes(self.root)

    def test_receiving_conflict_preserves_existing_workspace(self):
        _case_transfer_rejects_existing_conflict_before_restore(self.root)

    def test_missing_or_changed_creator_dependency_rejected(self):
        _case_transfer_rejects_missing_creator_or_changed_exact_test_reference(self.root)

    def test_launcher_actions_and_native_exit_contract_static(self):
        _case_windows_launcher_action_and_exit_contract_static()


if __name__=='__main__':
    unittest.main(verbosity=2)
