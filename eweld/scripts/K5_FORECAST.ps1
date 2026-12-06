[CmdletBinding()]
param(
    [ValidateSet('Plan','Validate','Run','Resume','Collect','Status','PackTransfer','VerifyTransfer','RestoreTransfer','SelfTest','Shape','Smoke','Freeze','TrainDev','Calibrate','Evaluate')]
    [string]$Action = 'Plan',
    [string]$Root = 'D:\jeet_eweld',
    [string]$Revision = 'main_v1',
    [string]$Models = '',
    [string]$Seeds = '',
    [ValidateRange(0,2147483647)][int]$JobLimit = 0,
    [string]$ReuseRoot = '',
    [string]$Destination = '',
    [string]$Bundle = ''
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$exitCode = 1
$helperLoaded = $false
$changedEnvironment = $false
$savedEnvironment = @{}
$runId = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ') + '_' + [Guid]::NewGuid().ToString('N')
$logDir = Join-Path ([IO.Path]::GetTempPath()) ('JEET_EWELD_K5_BOOTSTRAP\' + $runId)
$actionMap = @{
    Plan='inspect';Validate='validate';Run='run_all';Resume='resume';Collect='export';Status='status'
    PackTransfer='pack_transfer';VerifyTransfer='verify_transfer';RestoreTransfer='restore_transfer'
    SelfTest='selftest';Shape='shape';Smoke='smoke';Freeze='freeze';TrainDev='train_dev';Calibrate='calibrate';Evaluate='evaluate'
}
$report = [ordered]@{
    schema='JEET_EWELD_K5_LAUNCHER_V1'; started_utc=[DateTime]::UtcNow.ToString('o')
    root=$Root; action=$Action; revision=$Revision; scientific_status='NOT_DETERMINED_BY_LAUNCHER'
    gpu_process_inspection_requested=$false; cross_project_gpu_mutex_requested=$false
    gpu_concurrency_observed='NOT_MEASURED'; workspace_lock_owner='installed jeet_portable.common in Python'
    native_parser='NOT_RUN'; python_started=$false; python_exit_code=$null
    status='STARTING'; error=$null; final_exit_code=1
}
try {
    if ($env:OS -ne 'Windows_NT') { throw 'Run this entry point in Windows PowerShell on the EWELD PC.' }
    $helper = Join-Path $PSScriptRoot 'K5_LAUNCHER_COMMON.ps1'
    $tokens=$null;$errors=$null
    [Management.Automation.Language.Parser]::ParseFile($helper,[ref]$tokens,[ref]$errors) | Out-Null
    if (@($errors).Count -ne 0) { throw 'K5 launcher helper parser failed.' }
    . $helper
    $helperLoaded = $true
    $resolved = Get-K5Root $Root
    $report.root = $resolved
    $installed = [IO.Path]::GetFullPath((Join-Path $resolved 'eweld\scripts\K5_FORECAST.ps1'))
    if (-not $installed.Equals([IO.Path]::GetFullPath($PSCommandPath),[StringComparison]::OrdinalIgnoreCase)) {
        throw ('Run the installed launcher for the selected Root: ' + $installed)
    }
    Test-K5PowerShellParser @($PSCommandPath,$helper)
    $report.native_parser='PASS'
    $logDir=Join-Path $resolved ('.local\logs\spectral_k5_' + $runId)
    Assert-K5NoReparse $logDir
    Invoke-K5Retry { [IO.Directory]::CreateDirectory($logDir) | Out-Null }
    $python=Join-Path $resolved 'eweld\.venv_paper310\Scripts\python.exe'
    Assert-K5NoReparse $python
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw ('Dedicated EWELD Python is absent: ' + $python) }
    $codeRoot=Join-Path $resolved 'eweld\code'
    $cli=Join-Path $codeRoot 'jeet_forecast_k5_v1\cli.py'
    Assert-K5NoReparse $cli
    if (-not (Test-Path -LiteralPath $cli -PathType Leaf)) { throw ('K5 CLI is absent; run 00_INSTALL.ps1 first: ' + $cli) }
    $arguments=@('-B','-u','-m','jeet_forecast_k5_v1.cli','--root',$resolved,'--action',$actionMap[$Action],'--revision',$Revision)
    if ($Models) { $arguments+=@('--models',$Models) }
    if ($Seeds) { $arguments+=@('--seeds',$Seeds) }
    if ($JobLimit -ne 0) { $arguments+=@('--job-limit',([string]$JobLimit)) }
    if ($ReuseRoot) { $arguments+=@('--reuse-root',$ReuseRoot) }
    if ($Destination) { $arguments+=@('--destination',$Destination) }
    if ($Bundle) { $arguments+=@('--bundle',$Bundle) }
    $environment=[ordered]@{
        PYTHONPATH=$codeRoot;PYTHONUTF8='1';PYTHONIOENCODING='utf-8';PYTHONDONTWRITEBYTECODE='1';PYTHONNOUSERSITE='1'
        OMP_NUM_THREADS='1';OPENBLAS_NUM_THREADS='1';MKL_NUM_THREADS='1';NUMEXPR_NUM_THREADS='1';VECLIB_MAXIMUM_THREADS='1';BLIS_NUM_THREADS='1'
    }
    foreach ($key in $environment.Keys) { $savedEnvironment[$key]=[Environment]::GetEnvironmentVariable($key,'Process') }
    $changedEnvironment=$true
    foreach ($key in $environment.Keys) { [Environment]::SetEnvironmentVariable($key,[string]$environment[$key],'Process') }
    $report.python=$python;$report.arguments=$arguments;$report.python_started=$true
    Write-Host ('[' + [DateTime]::UtcNow.ToString('o') + '] SPECTRAL K5 | Action=' + $Action + ' | Root=' + $resolved)
    Write-Host ('Launcher logs: ' + $logDir)
    $exitCode=Invoke-K5LoggedNative -Executable $python -Arguments $arguments -LogPath (Join-Path $logDir 'CONSOLE.txt')
    $report.python_exit_code=[int]$exitCode
    if ($exitCode -eq 0) { $report.status='ACTION_RETURNED_ZERO' }
    elseif ($exitCode -eq 2) { $report.status='PARTIAL';Write-Warning 'K5 reported an incomplete stage. Inspect the Python RETURN ZIP; completed states remain available for Resume.' }
    else { $report.status='FAILED';Write-Warning ('K5 CLI returned exit ' + $exitCode + '. Inspect the RETURN ZIP and launcher evidence.') }
}
catch {
    $report.status='FAILED';$report.error=$_.Exception.Message
    if ($exitCode -eq 0) { $exitCode=1 }
    Write-Error $_ -ErrorAction Continue
}
finally {
    if ($changedEnvironment) {
        foreach ($key in $savedEnvironment.Keys) {
            try { [Environment]::SetEnvironmentVariable($key,$savedEnvironment[$key],'Process') }
            catch { Write-Warning ('Could not restore process variable ' + $key);if($exitCode -eq 0){$exitCode=1} }
        }
    }
    $report.finished_utc=[DateTime]::UtcNow.ToString('o');$report.final_exit_code=[int]$exitCode
    try {
        if ($helperLoaded) { Complete-K5Launcher $logDir $report }
        else {
            [IO.Directory]::CreateDirectory($logDir) | Out-Null
            $summary=Join-Path $logDir 'BOOTSTRAP_SUMMARY.json'
            [IO.File]::WriteAllText($summary,($report|ConvertTo-Json -Depth 20),(New-Object System.Text.UTF8Encoding($false)))
            Write-Host ('Launcher bootstrap evidence: ' + $summary)
        }
    }
    catch { Write-Warning ('Launcher evidence could not be completed: ' + $_.Exception.Message);Write-Host ('Preserved log folder: ' + $logDir);if($exitCode -eq 0){$exitCode=1} }
    Write-Host ('EWELD Spectral K5 launcher exit code: ' + [int]$exitCode)
}
exit ([int]$exitCode)
