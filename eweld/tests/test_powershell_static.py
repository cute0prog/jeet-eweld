"""EWELD V2 launcher boundary checks, plus optional native Windows fixtures.

Static checks are not a substitute for the Windows parser/Win32 fixtures. These
checks do not clone a repository, install packages, or read experiment data.
"""
from __future__ import annotations
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

EWELD=Path(__file__).resolve().parents[1]
SCRIPTS=EWELD/'scripts'
TOOLS=EWELD.parent/'tools'
COMMON=TOOLS/'COMMON.ps1'
INSTALLER=next((a/'00_INSTALL.ps1' for a in SCRIPTS.parents if (a/'00_INSTALL.ps1').is_file()),None)
ALL_PS=sorted(SCRIPTS.glob('*.ps1'))+sorted(TOOLS.glob('*.ps1'))+([INSTALLER] if INSTALLER else [])
PS=shutil.which('powershell.exe') if os.name=='nt' else None

def read(path): return path.read_text(encoding='utf-8-sig')

class PowerShellStaticTests(unittest.TestCase):
    def test_ps51_encoding_and_operators(self):
        self.assertGreaterEqual(len(ALL_PS),16)
        for p in ALL_PS:
            with self.subTest(file=p.name):
                b=p.read_bytes()
                self.assertTrue(b.startswith(b'\xef\xbb\xbf'))
                self.assertNotRegex(b,rb'(?<!\r)\n')
                self.assertNotIn('??',read(p));self.assertNotIn('?.',read(p))
    def test_action_wrappers_propagate_scalar_native_exit(self):
        actions={'01_PREFLIGHT':'preflight','02_INVENTORY':'inventory','03_PREPARE':'prepare',
                 '04_MODEL_PROBE':'model-probe','05_STATUS':'status','06_EXPORT':'export',
                 '07_PACK_TRANSFER':'pack-transfer','08_VERIFY_TRANSFER':'verify-transfer',
                 '10_RESTORE_TRANSFER':'restore-transfer','12_SELFTEST':'selftest','13_IMPORT_INPUTS':'import-inputs'}
        for name,action in actions.items():
            with self.subTest(wrapper=name):
                s=read(SCRIPTS/(name+'.ps1'))
                self.assertIn("-Action '"+action+"'",s)
                self.assertIn('exit $code',s)
                self.assertIn("$Root='D:\\jeet_eweld'",s)
                self.assertIn('..\\..\\tools\\COMMON.ps1',s)
                self.assertNotIn('pip',s)
        s=read(COMMON).split('function Invoke-PortableBackend',1)[1]
        self.assertIn('& $python @arguments | Out-Host',s)
        self.assertIn('$code=$LASTEXITCODE',s)
        self.assertIn('return [int]$code',s)
    def test_science_python_is_owned_and_never_path_or_vea_fallback(self):
        resolver=read(COMMON).split('function Get-PortablePython',1)[1].split('function Invoke-PortableBackend',1)[0]
        self.assertIn('$selected=$paths.Python',resolver)
        self.assertIn('$selected.Equals($paths.Python',resolver)
        self.assertIn('ENVIRONMENT_PROBE.py',resolver)
        for forbidden in ('VIRTUAL_ENV','Get-Command python','Get-Command py','import torch'):
            self.assertNotIn(forbidden,resolver)
        probe=read(TOOLS/'ENVIRONMENT_PROBE.py')
        compile(probe,'owned_env_metadata_probe','exec')
        self.assertIn('sys.prefix',probe);self.assertIn('sys.base_prefix',probe)
        self.assertIn('importlib.metadata',probe);self.assertNotIn('import torch',probe)
    def test_explicit_optional_input_source_and_management_routes(self):
        s=read(TOOLS/'JEET.ps1')
        for action in ('GitSetup','CreateEnv','ImportInputs','RunPrep','Save','Push','Pull','Export','Verify','Import'):
            self.assertIn("'"+action+"'",s)
        self.assertIn('Optional ImportInputs requires an explicit -SourceInputs',s)
        self.assertNotIn("$SourceInputs='D:",s)
        self.assertIn('[Parameter(Mandatory=$true)][string]$SourceInputs',read(SCRIPTS/'13_IMPORT_INPUTS.ps1'))
        self.assertIn('-MessageFile',s)
    def test_prep_preserves_first_failure_and_exports_once(self):
        s=read(SCRIPTS/'00_RUN_PREP.ps1')
        self.assertIn("$stages=@('01_PREFLIGHT.ps1','12_SELFTEST.ps1','02_INVENTORY.ps1','03_PREPARE.ps1','04_MODEL_PROBE.ps1','05_STATUS.ps1')",s)
        self.assertIn('if ($code -ne 0) { $primaryCode=$code;break }',s)
        self.assertEqual(s.count("Invoke-PrepChild '06_EXPORT.ps1'"),1)
        self.assertIn('$finalCode=$primaryCode',s);self.assertIn('exit $finalCode',s)
        self.assertIn("scope='PREPARATION_ONLY'",s)
        self.assertNotIn('09_GIT.ps1',s);self.assertNotIn('11_CREATE_ENV.ps1',s)
    def test_git_root_remote_and_destination_boundaries(self):
        c=read(COMMON);s=read(SCRIPTS/'09_GIT.ps1')
        self.assertIn('https://github.com/cute0prog/jeet-eweld.git',c)
        self.assertIn('jeet.expectedRemote',c);self.assertIn('--show-toplevel',c)
        self.assertIn('GIT_INDEX_FILE',c);self.assertIn('core.worktree',c)
        self.assertIn('Unrelated staged files exist',s)
        self.assertIn("@('add','--all','--')+$toStage.ToArray())",s)
        self.assertNotIn('$exclusions',s)
        self.assertNotIn(':(exclude)',s)
        # Stage only the documented source directories and reject unrelated index entries.
        self.assertIn("$saveDirectoryPaths=@('tools','eweld/code','eweld/scripts','eweld/configs','eweld/environment','eweld/docs','eweld/tests')",s)
        self.assertIn("$saveFilePaths=@('eweld/SOURCE_PROVENANCE.json','eweld/.gitattributes','.gitignore','.gitattributes','README_KO.md','README.md','LICENSE','LICENSE.txt')",s)
        self.assertEqual(s.count('if (-not (Test-SaveCodePath $path))'),2)
        self.assertIn("if ($toStage.Count -eq 0)",s)
        self.assertIn("@('ls-files','--cached','--others','--exclude-standard')",s)
        self.assertIn("@('pull','--ff-only'",s)
        self.assertIn("@('remote','get-url','--push','--all','origin')",s)
        self.assertIn("@('rev-list','--objects','HEAD','--not','--remotes=origin')",s)
        self.assertIn("@('commit','--file',$messageFile)",s)
        self.assertNotIn("'config','--global'",s)
    def test_git_allowlist_covers_shipped_attribute_files(self):
        # Compare the real shipped metadata inventory with the Save contract.
        # The prior small fixture omitted eweld/.gitattributes and missed this.
        s=read(SCRIPTS/'09_GIT.ps1')
        def values(name):
            matches=re.findall(r'\$'+name+r'\s*=\s*@\(([^)]*)\)',s)
            self.assertEqual(len(matches),1)
            return re.findall(r"'([^']*)'",matches[0])
        directories=values('saveDirectoryPaths')
        files=values('saveFilePaths')
        for directory in (EWELD.parent,EWELD,TOOLS):
            path=directory/'.gitattributes'
            with self.subTest(path=str(path)):
                self.assertTrue(path.is_file(),'Shipped Git attributes file is missing')
                relative=path.relative_to(EWELD.parent).as_posix()
                self.assertTrue(relative in files or any(relative.startswith(d+'/') for d in directories),
                                'Shipped metadata is outside the Save allowlist: '+relative)
    def test_owned_env_creator_checks_existing_and_never_reinstalls_it(self):
        s=read(SCRIPTS/'11_CREATE_ENV.ps1')
        self.assertLess(s.index('The nonempty dedicated environment'),s.index("'m','venv'") if "'m','venv'" in s else s.index("'-m','venv'"))
        self.assertIn('requirements.lock.txt',s);self.assertIn('requirements.torch.txt',s)
        self.assertIn("sys.version_info[:2]==(3,10)",s)
        self.assertIn("$python=Get-PortablePython $paths.Root $paths.Python",s)
        # The repair separates CUDA Torch, pip bootstrap and all fixed PyPI pins.
        # Verify the installation boundary and policy, not the old two-call spelling.
        installs=[line for line in s.splitlines() if '$exitCode=Invoke-EweldPip $python' in line]
        self.assertEqual(len(installs),3)
        for call in installs:
            for option in ("'--prefix',$paths.Venv", "'--no-deps'", "'--only-binary=:all:'", "'--no-input'"):
                self.assertIn(option,call)
        self.assertIn("'https://download.pytorch.org/whl/cu121'",installs[0])
        self.assertIn("'--requirement',$torchLock",installs[0])
        self.assertIn("'https://pypi.org/simple'",installs[1])
        self.assertIn("'pip==25.3'",installs[1])
        self.assertIn("'https://pypi.org/simple'",installs[2])
        self.assertIn("'--requirement',$lock",installs[2])
        self.assertIn("'PIP_CONFIG_FILE','nul','Process'",s)
        self.assertIn("finally { [Environment]::SetEnvironmentVariable('PIP_CONFIG_FILE',$previousConfig,'Process') }",s)
        self.assertIn("@('-I','-m','pip','--isolated')+$PipArguments",s)
        for required_gate in ("if ($check.ExitCode -ne 0)", "if ($pipCheck.ExitCode -ne 0)", "if ($freezeAll.ExitCode -ne 0)"):
            self.assertLess(s.index(required_gate),s.index("$record.status='CREATED_PREFLIGHT_REQUIRED'"))
        self.assertNotIn("Invoke-LoggedExternal $base @('-I','-m','pip'",s)
        self.assertIn('-ResumeEnvironment',s);self.assertIn('base_python_sha256',s)
        self.assertIn('$prior.status -notin',s);self.assertIn('Enter-WorkspaceWriteLock',s)
        self.assertNotIn('Remove-Item',s);self.assertNotIn('--upgrade',s)
        code=s.split("$baseProbe=@'",1)[1].split("'@",1)[0]
        compile(code.strip(),'base_python_probe','exec')
        self.assertNotIn('"',code)
    def test_atomic_io_bounded_sharing_retry(self):
        s=read(COMMON)
        self.assertIn('MoveFileExW',s);self.assertIn('$moveFlags=8',s)
        self.assertIn('@(5,32,33)',s);self.assertIn('$attempt -lt 7',s)
        self.assertNotIn('[System.IO.File]::Replace',s)
        self.assertIn('Committed bytes differ',s)
    def test_installer_staged_clone_input_rename_and_conflict_gates(self):
        if not INSTALLER:self.skipTest('Installer is outside a plain Git clone')
        s=read(INSTALLER)
        self.assertLess(s.index('Package SHA/size mismatch'),s.index("'clone'"))
        self.assertIn("@('clone','--',$script:ExpectedRemote,$stageRoot)",s)
        self.assertNotIn("@('clone','--',$script:ExpectedRemote,$paths.Root)",s)
        self.assertIn('Both Root\\inputs and Root\\eweld\\inputs exist',s)
        self.assertIn('A non-Git root may contain only inputs',s)
        self.assertLess(s.index('Existing file differs and was not overwritten'),s.index('[IO.Directory]::Move((Join-Path $stageRoot'))
        self.assertLess(s.index('[IO.Directory]::Move((Join-Path $stageRoot'),s.index('[IO.Directory]::Move($oldInputs'))
        self.assertIn('Write-AtomicBytes $target $bytes -NoClobber',s)
        self.assertIn('full_file_sha256_verified=$false',s)
        self.assertIn('existing_remote_history_preserved=$true',s)
        self.assertIn("phase='INPUTS_RENAME_PLANNED'",s)
        self.assertIn('SAME_VOLUME_DIRECTORY_RENAME_RECOVERED',s)
        self.assertIn('Final installed file SHA256 mismatch',s)
        self.assertIn('Enter-WorkspaceWriteLock',s)
        self.assertIn('package_manifest_sha256',s)
        self.assertNotIn("'pip'",s);self.assertNotIn("'push'",s)
        self.assertNotIn("'init'",s)
    def test_mutations_share_python_workspace_byte_lock(self):
        c=read(COMMON)
        self.assertIn("'WORK.lock'",c);self.assertIn('$stream.Lock(0,1)',c)
        self.assertIn('$Handle.Stream.Unlock(0,1)',c)
        self.assertIn('OS byte lock is authoritative',c)
        for p in (TOOLS/'JEET.ps1',SCRIPTS/'11_CREATE_ENV.ps1',SCRIPTS/'09_GIT.ps1'):
            self.assertIn('Enter-WorkspaceWriteLock',read(p))
            self.assertIn('Exit-WorkspaceWriteLock',read(p))
    def test_no_global_policy_admin_or_destructive_git(self):
        for p in ALL_PS:
            with self.subTest(file=p.name):
                s=read(p)
                self.assertIsNone(re.search(r'(?i)\b(?:Invoke-Expression|Set-ExecutionPolicy|takeown|icacls|Format-Volume)\b',s))
                for banned in ('-Verb RunAs','--force','--hard',"'reset'","'clean'","'rebase'",'Compress-Archive'):
                    self.assertNotIn(banned,s)

@unittest.skipUnless(PS,'Windows PowerShell runtime is unavailable on this host')
class PowerShellWindowsIntegrationTests(unittest.TestCase):
    def run_ps(self,command,extra=None):
        env=os.environ.copy();env.update(JEET_PS_COMMON=str(COMMON),JEET_PS_SCRIPTS=str(SCRIPTS),JEET_PS_TOOLS=str(TOOLS),JEET_PS_INSTALLER=str(INSTALLER or ''))
        if extra:env.update(extra)
        r=subprocess.run([PS,'-NoProfile','-NonInteractive','-Command',command],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=45,env=env,check=False)
        self.assertEqual(r.returncode,0,r.stdout.decode('utf-8',errors='replace'))
    def test_native_parser(self):
        self.run_ps(r"""
$ErrorActionPreference='Stop'
$files=@(Get-ChildItem -LiteralPath $env:JEET_PS_SCRIPTS -Filter '*.ps1')+@(Get-ChildItem -LiteralPath $env:JEET_PS_TOOLS -Filter '*.ps1')
if ($env:JEET_PS_INSTALLER) { $files+=Get-Item -LiteralPath $env:JEET_PS_INSTALLER }
foreach ($file in $files) {
  $tokens=$null;$issues=$null
  [Management.Automation.Language.Parser]::ParseFile($file.FullName,[ref]$tokens,[ref]$issues)|Out-Null
  if ($issues.Count) { $issues|Format-List|Out-String|Write-Host;exit 2 }
}
Write-Host ('NATIVE_PARSER_PASS files='+$files.Count)
""")
    def test_native_atomic_replace_sharing_and_no_clobber(self):
        with tempfile.TemporaryDirectory(prefix='jeet_ps_fixture_') as directory:
            self.run_ps(r"""
$ErrorActionPreference='Stop'
. $env:JEET_PS_COMMON
$path=Join-Path $env:JEET_PS_FIXTURE 'fixture [literal].json'
$encoding=New-Object Text.UTF8Encoding($false)
$a=$encoding.GetBytes('{"stage":1}');$b=$encoding.GetBytes('{"stage":2}');$c=$encoding.GetBytes('{"stage":3}')
Write-AtomicBytes $path $a;Write-AtomicBytes $path $b;Write-AtomicBytes $path $c
if ((Get-BytesSha256 ([IO.File]::ReadAllBytes($path))) -ne (Get-BytesSha256 $c)) {throw 'Readback mismatch.'}
$denied=$false;$hold=[IO.File]::Open($path,[IO.FileMode]::Open,[IO.FileAccess]::ReadWrite,[IO.FileShare]::None)
$clock=[Diagnostics.Stopwatch]::StartNew()
try {try {Write-AtomicBytes $path $a} catch {$denied=$true}} finally {$hold.Dispose();$clock.Stop()}
if (-not $denied -or $clock.Elapsed.TotalSeconds -gt 20) {throw 'Sharing denial/retry bound failed.'}
if ((Get-BytesSha256 ([IO.File]::ReadAllBytes($path))) -ne (Get-BytesSha256 $c)) {throw 'Denied write changed original.'}
Write-AtomicBytes $path $a
$conflict=$false;try {Write-AtomicBytes $path $b -NoClobber} catch {$conflict=$true}
if (-not $conflict -or (Get-BytesSha256 ([IO.File]::ReadAllBytes($path))) -ne (Get-BytesSha256 $a)) {throw 'NoClobber failed.'}
Write-AtomicBytes $path ([byte[]]@())
if ((Get-Item -LiteralPath $path).Length -ne 0) {throw 'Empty write failed.'}
""",{'JEET_PS_FIXTURE':directory})
    def test_python_byte_lock_blocks_powershell_mutation(self):
        import msvcrt
        with tempfile.TemporaryDirectory(prefix='jeet_ps_lock_') as directory:
            local=Path(directory)/'.local';local.mkdir()
            path=local/'WORK.lock';path.write_bytes(b'0')
            with path.open('r+b') as stream:
                msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
                try:
                    self.run_ps(r"""
$ErrorActionPreference='Stop'
. $env:JEET_PS_COMMON
$blocked=$false
try { $handle=Enter-WorkspaceWriteLock $env:JEET_PS_FIXTURE 'native lock fixture';Exit-WorkspaceWriteLock $handle }
catch { if ($_.Exception.Message -match 'holds WORK.lock') { $blocked=$true } }
if (-not $blocked) { throw 'Python-owned byte lock did not block PowerShell.' }
""",{'JEET_PS_FIXTURE':directory})
                finally:
                    stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            self.run_ps(r"""
$ErrorActionPreference='Stop'
. $env:JEET_PS_COMMON
$handle=Enter-WorkspaceWriteLock $env:JEET_PS_FIXTURE 'native lock fixture'
Exit-WorkspaceWriteLock $handle
if (Test-Path -LiteralPath (Join-Path $env:JEET_PS_FIXTURE '.local\ACTIVE_OPERATION.json')) { throw 'Owned marker remained after normal release.' }
""",{'JEET_PS_FIXTURE':directory})
    def test_external_python_rejected_before_invocation(self):
        with tempfile.TemporaryDirectory(prefix='jeet_ps_owner_') as directory:
            self.run_ps(r"""
$ErrorActionPreference='Stop'
. $env:JEET_PS_COMMON
$external=Join-Path $env:JEET_PS_FIXTURE 'some_other_environment\Scripts\python.exe'
$rejected=$false
try {Get-PortablePython $env:JEET_PS_FIXTURE $external|Out-Null} catch {if ($_.Exception.Message -match 'uses only') {$rejected=$true}}
if (-not $rejected) {throw 'External Python was not rejected by ownership check.'}
""",{'JEET_PS_FIXTURE':directory})

if __name__=='__main__':unittest.main()
