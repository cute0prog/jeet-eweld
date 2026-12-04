[CmdletBinding()]
param([string]$Root='D:\jeet_eweld',[string]$BasePython,[switch]$ResumeEnvironment)
$ErrorActionPreference='Stop'
$workspaceWriteLock=$null
$record=$null
$logRoot=$null
# Keep pip configuration changes inside this process and restore them even on failure.
# --isolated skips user settings; os.devnull also disables global/site pip.ini.
function Invoke-EweldPip([string]$Python,[string[]]$PipArguments,[string]$LogPath) {
    $previousConfig=[Environment]::GetEnvironmentVariable('PIP_CONFIG_FILE','Process')
    try {
        [Environment]::SetEnvironmentVariable('PIP_CONFIG_FILE','nul','Process')
        return (Invoke-LoggedExternal $Python (@('-I','-m','pip','--isolated')+$PipArguments) $LogPath)
    }
    finally { [Environment]::SetEnvironmentVariable('PIP_CONFIG_FILE',$previousConfig,'Process') }
}
try {
    . (Join-Path $PSScriptRoot '..\..\tools\COMMON.ps1')
    $paths=Assert-InstalledRoot $Root $PSScriptRoot
    Assert-NoReparse $paths.Venv
    $workspaceWriteLock=Enter-WorkspaceWriteLock $paths.Root 'CreateEnv'
    $lock=Join-Path $paths.Environment 'requirements.lock.txt'
    $torchLock=Join-Path $paths.Environment 'requirements.torch.txt'
    foreach ($file in @($lock,$torchLock)) { if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw ('Reviewed environment lock is absent: '+$file) } }
    $lockSha=(Get-FileHash -LiteralPath $lock -Algorithm SHA256).Hash.ToLowerInvariant()
    $torchSha=(Get-FileHash -LiteralPath $torchLock -Algorithm SHA256).Hash.ToLowerInvariant()
    $probe=Join-Path $paths.Tools 'ENVIRONMENT_PROBE.py'
    $state=Join-Path $paths.Local 'environment_create.json'
    $resume=$false
    $nonempty=$false
    if (Test-Path -LiteralPath $paths.Venv) {
        if (-not (Test-Path -LiteralPath $paths.Venv -PathType Container)) { throw 'Dedicated environment path is not a directory.' }
        $nonempty=@(Get-ChildItem -LiteralPath $paths.Venv -Force).Count -gt 0
    }
    if ($nonempty) {
        $complete=$false
        try {
            $python=Get-PortablePython $paths.Root $paths.Python
            $check=Invoke-Capture $python @('-I','-B',$probe,'--owned-root',$paths.Venv,'--lock',$lock,'--torch-lock',$torchLock)
            if ($check.Text) { Write-Host $check.Text }
            $pipCheck=Invoke-Capture $python @('-I','-m','pip','--isolated','check')
            if ($pipCheck.Text) { Write-Host $pipCheck.Text }
            $complete=($check.ExitCode -eq 0 -and $pipCheck.ExitCode -eq 0)
        }
        catch { Write-Warning ('Existing environment verification: '+$_.Exception.Message) }
        if ($complete) {
            Write-Host 'Existing dedicated EWELD environment matches its locks; no installation was repeated. Run Preflight next.'
            exit 0
        }
        if (-not $ResumeEnvironment) { throw 'The nonempty dedicated environment is incomplete or differs from the lock. It was preserved. Only a matching tool-created incomplete environment can be resumed explicitly with -ResumeEnvironment.' }
        if (-not (Test-Path -LiteralPath $state -PathType Leaf)) { throw 'ResumeEnvironment requires the original tool-owned creation journal. No environment was changed.' }
        Assert-NoReparse $state
        $prior=Get-Content -LiteralPath $state -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($prior.schema -ne 'JEET_EWELD_ENVIRONMENT_CREATE_V2' -or $prior.project -ne 'eweld' -or
            $prior.root -ne $paths.Root -or $prior.venv -ne $paths.Venv -or $prior.python_exe -ne $paths.Python -or
            $prior.requirements_sha256 -ne $lockSha -or $prior.torch_requirements_sha256 -ne $torchSha -or
            $prior.status -notin @('CREATING','FAILED_PRESERVED')) { throw 'Environment resume journal does not match this owned root, incomplete state, and both locks. It was preserved.' }
        $base=Get-FullLocalPath ([string]$prior.base_python) 'Recorded base Python'
        if ($BasePython -and -not (Get-FullLocalPath $BasePython 'BasePython').Equals($base,[StringComparison]::OrdinalIgnoreCase)) { throw 'ResumeEnvironment must use the exact recorded base Python. Omit -BasePython to use that recorded path.' }
        Assert-NoReparse $base
        if (-not (Test-Path -LiteralPath $base -PathType Leaf) -or (Get-FileHash -LiteralPath $base -Algorithm SHA256).Hash.ToLowerInvariant() -ne $prior.base_python_sha256) { throw 'The recorded base Python binary is absent or changed; no environment was modified.' }
        $resume=$true
    }
    else {
        if ($ResumeEnvironment) { throw 'There is no incomplete nonempty environment to resume. Run CreateEnv without -ResumeEnvironment.' }
        if ($BasePython) { $base=Get-FullLocalPath $BasePython 'BasePython' }
        else {
            $launcher=Get-Command py.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
            if (-not $launcher) { throw 'Python launcher is unavailable. Provide -BasePython pointing to the installed base Python 3.10 executable.' }
            $found=Invoke-Capture $launcher.Source @('-3.10','-c','import sys; print(sys.executable)')
            if ($found.ExitCode -ne 0) { throw 'Python 3.10 was not found. No download or installation was started.' }
            $base=$found.Text.Trim()
        }
    }
    if (-not (Test-Path -LiteralPath $base -PathType Leaf)) { throw 'Base Python executable does not exist.' }
    # Discover only the underlying interpreter; never install into a supplied environment.
    $baseProbe=@'
import json, pathlib, platform, struct, sys; print(json.dumps({'version':platform.python_version(),'bits':struct.calcsize('P')*8,'base_exe':str(pathlib.Path(sys.base_prefix)/'python.exe'),'allowed':sys.version_info[:2]==(3,10) and struct.calcsize('P')*8==64})); sys.exit(0 if sys.version_info[:2]==(3,10) and struct.calcsize('P')*8==64 else 3)
'@
    $info=Invoke-Capture $base @('-I','-B','-c',$baseProbe)
    if ($info.ExitCode -ne 0) { if ($info.Text) { Write-Host $info.Text };throw 'A 64-bit Python 3.10 base interpreter is required (reference patch 3.10.10).' }
    $baseInfo=$info.Text | ConvertFrom-Json
    $resolvedBase=Get-FullLocalPath ([string]$baseInfo.base_exe) 'Underlying base Python'
    if ($resume -and -not $resolvedBase.Equals($base,[StringComparison]::OrdinalIgnoreCase)) { throw 'Recorded base resolves to a different interpreter. Resume was stopped before environment changes.' }
    $base=$resolvedBase
    Assert-NoReparse $base
    if (-not (Test-Path -LiteralPath $base -PathType Leaf)) { throw 'The underlying base Python executable could not be resolved.' }
    $baseSha=(Get-FileHash -LiteralPath $base -Algorithm SHA256).Hash.ToLowerInvariant()
    $logRoot=Join-Path $paths.Local ('logs\environment_'+[DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')+'_'+[Guid]::NewGuid().ToString('N'))
    [IO.Directory]::CreateDirectory($logRoot) | Out-Null
    if (Test-Path -LiteralPath $state -PathType Leaf) {
        Write-AtomicBytes (Join-Path $logRoot 'environment_create_before.json') ([IO.File]::ReadAllBytes($state))
    }
    if ($resume) {
        $record=$prior
        $record.resume_count=[int]$record.resume_count+1
        $record.status='CREATING';$record.error=$null;$record.completed_utc=$null
    }
    else {
        $record=[pscustomobject][ordered]@{schema='JEET_EWELD_ENVIRONMENT_CREATE_V2';project='eweld';status='CREATING';root=$paths.Root;venv=$paths.Venv;python_exe=$paths.Python;
            base_python=$base;base_python_version=$baseInfo.version;base_python_sha256=$baseSha;requirements_sha256=$lockSha;torch_requirements_sha256=$torchSha;
            global_environment_modified=$false;external_environment_modified=$false;at_utc=[DateTime]::UtcNow.ToString('o');completed_utc=$null;error=$null;resume_count=0}
    }
    $policy=[ordered]@{
        revision='JEET_EWELD_CREATE_ENV_FIX_V2_R1'
        pip_bootstrap='pip==25.3'
        torch_index='https://download.pytorch.org/whl/cu121'
        general_index='https://pypi.org/simple'
        sequence=@('torch_only_with_existing_pip','bootstrap_pip','locked_non_torch','metadata_87','pip_check')
        dependency_resolution='disabled; every research package is explicitly pinned'
        source_distributions_allowed=$false
        pip_config='process-local nul, restored after each install'
        cache_policy='keep existing pip cache; reuse is possible, not guaranteed'
        source_locks_changed=$false
        resumed_venv_recreated=$false
    }
    $record | Add-Member -NotePropertyName install_revision -NotePropertyValue $policy.revision -Force
    $record | Add-Member -NotePropertyName last_log_root -NotePropertyValue $logRoot -Force
    Write-AtomicJson (Join-Path $logRoot 'install_policy.json') $policy
    Write-AtomicJson $state $record
    if ($resume) {
        Write-AtomicBytes (Join-Path $logRoot 'venv_create.txt') ([Text.Encoding]::UTF8.GetBytes("RESUME: existing owned virtual environment reused; no venv recreation.`n"))
    }
    else {
        $exitCode=Invoke-LoggedExternal $base @('-I','-B','-m','venv',$paths.Venv) (Join-Path $logRoot 'venv_create.txt')
        if ($exitCode -ne 0) { throw 'Dedicated virtual environment creation failed; partial files were preserved.' }
    }
    $python=Get-PortablePython $paths.Root $paths.Python
    Write-Host ('Environment logs: '+$logRoot)
    $pipBefore=Invoke-Capture $python @('-I','-m','pip','--isolated','--version')
    Write-AtomicBytes (Join-Path $logRoot 'pip_version_before.txt') ([Text.Encoding]::UTF8.GetBytes($pipBefore.Text+"`n"))
    if ($pipBefore.ExitCode -ne 0) { throw 'pip is unavailable in the owned environment. No source or virtual environment was deleted; see pip_version_before.txt.' }
    Write-Host $pipBefore.Text

    # Use the existing pip first: upgrading old pip can change its HTTP-cache format.
    # The user's Torch wheel itself was accepted; only its dependency resolution failed.
    # An incomplete environment is not marked ready until all pins and pip check pass.
    Write-Host 'STEP 1/3: CUDA Torch only, with dependency resolution disabled; keep existing download cache.'
    $exitCode=Invoke-EweldPip $python @('install','--prefix',$paths.Venv,'--disable-pip-version-check','--no-input','--no-deps','--only-binary=:all:','--index-url','https://download.pytorch.org/whl/cu121','--requirement',$torchLock) (Join-Path $logRoot 'torch_install.txt')
    if ($exitCode -ne 0) { throw 'Torch-only wheel installation failed. Environment/cache/logs were preserved; see torch_install.txt.' }

    Write-Host 'STEP 2/3: pip==25.3 from PyPI, inside the owned EWELD environment.'
    $exitCode=Invoke-EweldPip $python @('install','--prefix',$paths.Venv,'--disable-pip-version-check','--no-input','--no-deps','--only-binary=:all:','--index-url','https://pypi.org/simple','pip==25.3') (Join-Path $logRoot 'pip_bootstrap.txt')
    if ($exitCode -ne 0) { throw 'Pinned pip bootstrap failed; see pip_bootstrap.txt. The owned environment and cache were preserved.' }
    $pipAfter=Invoke-Capture $python @('-I','-m','pip','--isolated','--version')
    Write-AtomicBytes (Join-Path $logRoot 'pip_version_after.txt') ([Text.Encoding]::UTF8.GetBytes($pipAfter.Text+"`n"))
    if ($pipAfter.ExitCode -ne 0 -or $pipAfter.Text -notmatch '^pip 25\.3 ') { throw 'pip bootstrap version could not be verified; see pip_version_after.txt.' }

    Write-Host 'STEP 3/3: 86 exact non-Torch pins from PyPI; install wheels only, without resolving extra packages.'
    $exitCode=Invoke-EweldPip $python @('install','--prefix',$paths.Venv,'--disable-pip-version-check','--no-input','--no-deps','--only-binary=:all:','--index-url','https://pypi.org/simple','--requirement',$lock,'--report',(Join-Path $logRoot 'locked_install_report.json')) (Join-Path $logRoot 'locked_install.txt')
    if ($exitCode -ne 0) { throw 'Locked wheel installation failed. Pins were not relaxed and source compilation was not attempted. See locked_install.txt.' }
    $check=Invoke-Capture $python @('-I','-B',$probe,'--owned-root',$paths.Venv,'--lock',$lock,'--torch-lock',$torchLock)
    Write-AtomicBytes (Join-Path $logRoot 'environment_metadata_check.json') ([Text.Encoding]::UTF8.GetBytes($check.Text+"`n"))
    if ($check.ExitCode -ne 0) { throw 'Installed package metadata differs from the reviewed lock.' }
    $pipCheck=Invoke-Capture $python @('-I','-m','pip','--isolated','check')
    Write-AtomicBytes (Join-Path $logRoot 'pip_check.txt') ([Text.Encoding]::UTF8.GetBytes($pipCheck.Text+"`n"))
    if ($pipCheck.ExitCode -ne 0) { throw 'pip check reported a dependency conflict in the new environment.' }
    $freeze=Invoke-Capture $python @('-I','-m','pip','--isolated','freeze')
    if ($freeze.ExitCode -ne 0) { throw 'Cannot record installed environment freeze.' }
    Write-AtomicBytes (Join-Path $logRoot 'installed_environment_freeze.txt') ([Text.Encoding]::UTF8.GetBytes($freeze.Text+"`n"))
    $freezeAll=Invoke-Capture $python @('-I','-m','pip','--isolated','freeze','--all')
    if ($freezeAll.ExitCode -ne 0) { throw 'Cannot record the full environment including installer-tool versions.' }
    Write-AtomicBytes (Join-Path $logRoot 'installed_environment_freeze_all.txt') ([Text.Encoding]::UTF8.GetBytes($freezeAll.Text+"`n"))
    $record.status='CREATED_PREFLIGHT_REQUIRED';$record.completed_utc=[DateTime]::UtcNow.ToString('o')
    Write-AtomicJson $state $record
    Write-Host ('Dedicated EWELD environment ready: '+$paths.Venv)
    Write-Host 'Run Preflight or RunPrep. Creating an environment is not a GPU/model training test.'
    exit 0
}
catch {
    $failure=$_
    if ($null -ne $record) {
        try { $record.status='FAILED_PRESERVED';$record.error=$failure.Exception.Message;Write-AtomicJson $state $record } catch { Write-Warning 'Could not update the environment failure record.' }
    }
    if ($logRoot) { Write-Host ('Environment logs preserved: '+$logRoot) }
    Write-Error $failure -ErrorAction Continue;exit 1
}
finally { if ($null -ne $workspaceWriteLock) { Exit-WorkspaceWriteLock $workspaceWriteLock } }
