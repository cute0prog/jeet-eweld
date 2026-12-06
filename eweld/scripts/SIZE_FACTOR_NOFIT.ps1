[CmdletBinding()]
param(
    [ValidateSet('Check','Run','Resume','Collect','PackTransfer')]
    [string]$Action = 'Check',
    [string]$Root = '',
    [string]$Python = '',
    [string]$Destination = ''
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$exitCode = 1
$helperLoaded = $false
$changedEnvironment = $false
$savedEnvironment = @{}
$runId = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ') + '_' + [Guid]::NewGuid().ToString('N')
$logDir = Join-Path ([IO.Path]::GetTempPath()) ('JEET_EWELD_NOFIT_BOOTSTRAP\' + $runId)
$report = [ordered]@{
    schema='JEET_EWELD_SIZE_FACTOR_NOFIT_LAUNCHER_V1'
    started_utc=[DateTime]::UtcNow.ToString('o'); root=$Root; action=$Action
    scope='STORED_PREDICTION_SIZE_FACTOR_ONE'; scientific_status='NOT_DETERMINED_BY_LAUNCHER'
    requested_new_training=0; requested_forward_inference=0
    gpu_process_inspection_requested=$false; cross_project_gpu_mutex_requested=$false
    native_parser='NOT_RUN'; python_started=$false; python_exit_code=$null
    status='STARTING'; error=$null; final_exit_code=1
}
try {
    if ($env:OS -ne 'Windows_NT' -or $PSVersionTable.PSVersion.Major -lt 5) {
        throw 'Use Windows PowerShell 5.1 or later on the EWELD PC.'
    }
    $helper = Join-Path $PSScriptRoot 'SIZE_FACTOR_NOFIT_COMMON.ps1'
    $tokens = $null; $parseErrors = $null
    [Management.Automation.Language.Parser]::ParseFile($helper, [ref]$tokens, [ref]$parseErrors) | Out-Null
    if (@($parseErrors).Count -ne 0) { throw 'No-fit launcher helper parser failed.' }
    . $helper
    $helperLoaded = $true
    if (-not $Root) { $Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot) }
    $resolved = Get-NoFitRoot $Root
    $report.root = $resolved
    $installed = [IO.Path]::GetFullPath((Join-Path $resolved 'eweld\scripts\SIZE_FACTOR_NOFIT.ps1'))
    if (-not $installed.Equals([IO.Path]::GetFullPath($PSCommandPath), [StringComparison]::OrdinalIgnoreCase)) {
        throw ('Run the launcher installed in the selected Root: ' + $installed)
    }
    Test-NoFitPowerShellParser @($PSCommandPath, $helper)
    $report.native_parser = 'PASS'
    $logDir = Join-Path $resolved ('.local\logs\nofit_size_factor_' + $runId)
    Assert-NoFitNoReparse $logDir
    Invoke-NoFitRetry { [IO.Directory]::CreateDirectory($logDir) | Out-Null }
    if (-not $Python) { $Python = Join-Path $resolved 'eweld\.venv_paper310\Scripts\python.exe' }
    $Python = [IO.Path]::GetFullPath($Python)
    Assert-NoFitNoReparse $Python
    if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
        throw ('Existing EWELD Python is missing: ' + $Python + '. Use -Python for an existing compatible environment; no environment is installed here.')
    }
    $codeRoot = Join-Path $resolved 'eweld\code'
    $cli = Join-Path $codeRoot 'jeet_size_nofit_v1\cli.py'
    $authority = Join-Path $resolved 'eweld\configs\nofit_size_factor_v1\authority'
    Assert-NoFitNoReparse $cli
    Assert-NoFitNoReparse $authority
    if (-not (Test-Path -LiteralPath $cli -PathType Leaf)) { throw ('No-fit CLI is missing: ' + $cli + '. Run 00_INSTALL_AND_CHECK.ps1 first.') }
    if (-not (Test-Path -LiteralPath $authority -PathType Container)) { throw ('No-fit authority package is missing: ' + $authority) }
    $arguments = @('-B','-u','-m','jeet_size_nofit_v1.cli','--root',$resolved,'--action',$Action,'--authority',$authority)
    if ($Destination) {
        if ($Action -ne 'PackTransfer') { throw '-Destination is used only with -Action PackTransfer.' }
        $arguments += @('--destination', $Destination)
    }
    $priorPythonPath = [Environment]::GetEnvironmentVariable('PYTHONPATH', 'Process')
    $newPythonPath = $codeRoot
    if ($priorPythonPath) { $newPythonPath += [IO.Path]::PathSeparator + $priorPythonPath }
    $environment = [ordered]@{
        PYTHONPATH=$newPythonPath; PYTHONUTF8='1'; PYTHONIOENCODING='utf-8'; PYTHONDONTWRITEBYTECODE='1'; PYTHONNOUSERSITE='1'
        OMP_NUM_THREADS='1'; OPENBLAS_NUM_THREADS='1'; MKL_NUM_THREADS='1'; NUMEXPR_NUM_THREADS='1'
    }
    foreach ($key in $environment.Keys) { $savedEnvironment[$key] = [Environment]::GetEnvironmentVariable($key, 'Process') }
    $changedEnvironment = $true
    foreach ($key in $environment.Keys) { [Environment]::SetEnvironmentVariable($key, [string]$environment[$key], 'Process') }
    $report.python=$Python; $report.arguments=$arguments; $report.python_started=$true
    Write-Host ('[' + [DateTime]::UtcNow.ToString('o') + '] SIZE FACTOR NO-FIT | Action=' + $Action + ' | Root=' + $resolved)
    Write-Host ('Launcher logs: ' + $logDir)
    $exitCode = Invoke-NoFitLoggedNative -Executable $Python -Arguments $arguments -LogPath (Join-Path $logDir 'CONSOLE.txt')
    $report.python_exit_code = [int]$exitCode
    if ($exitCode -eq 0) { $report.status='ACTION_RETURNED_ZERO' }
    elseif ($exitCode -eq 2) {
        $report.status='PARTIAL'
        Write-Warning 'The no-fit action is incomplete. Completed analysis units remain available for Resume; inspect the Python result ZIP.'
    }
    else {
        $report.status='FAILED'
        Write-Warning ('No-fit Python returned exit ' + $exitCode + '. Inspect the result and launcher evidence; do not rerun K3/K5 training.')
    }
}
catch {
    $report.status='FAILED'; $report.error=$_.Exception.Message
    if ($exitCode -eq 0) { $exitCode=1 }
    Write-Error $_ -ErrorAction Continue
}
finally {
    if ($changedEnvironment) {
        foreach ($key in $savedEnvironment.Keys) {
            try { [Environment]::SetEnvironmentVariable($key, $savedEnvironment[$key], 'Process') }
            catch { Write-Warning ('Could not restore process environment variable ' + $key); if ($exitCode -eq 0) { $exitCode=1 } }
        }
    }
    $report.finished_utc=[DateTime]::UtcNow.ToString('o'); $report.final_exit_code=[int]$exitCode
    try {
        if ($helperLoaded) { Complete-NoFitLauncher $logDir $report }
        else {
            [IO.Directory]::CreateDirectory($logDir) | Out-Null
            $summary=Join-Path $logDir 'BOOTSTRAP_SUMMARY.json'
            [IO.File]::WriteAllText($summary, ($report | ConvertTo-Json -Depth 30), (New-Object System.Text.UTF8Encoding($false)))
            Write-Host ('Launcher bootstrap evidence: ' + $summary)
            Add-Type -AssemblyName System.IO.Compression.FileSystem
            [IO.Compression.ZipFile]::CreateFromDirectory($logDir, ($logDir+'.zip'), [IO.Compression.CompressionLevel]::Optimal, $false)
            Write-Host ('Launcher bootstrap ZIP: ' + $logDir + '.zip')
        }
    }
    catch {
        Write-Warning ('Launcher evidence could not be completed: ' + $_.Exception.Message)
        Write-Host ('Preserved log folder: ' + $logDir)
        if ($exitCode -eq 0) { $exitCode=1 }
        $report.final_exit_code=[int]$exitCode
        $report.evidence_error=$_.Exception.Message
        try {
            $fallback=Join-Path ([IO.Path]::GetTempPath()) ('JEET_EWELD_NOFIT_BOOTSTRAP\'+$runId+'_fallback')
            [IO.Directory]::CreateDirectory($fallback)|Out-Null
            [IO.File]::WriteAllText((Join-Path $fallback 'BOOTSTRAP_SUMMARY.json'), ($report|ConvertTo-Json -Depth 30), (New-Object System.Text.UTF8Encoding($false)))
            Add-Type -AssemblyName System.IO.Compression.FileSystem
            [IO.Compression.ZipFile]::CreateFromDirectory($fallback,($fallback+'.zip'),[IO.Compression.CompressionLevel]::Optimal,$false)
            Write-Host ('Fallback launcher evidence ZIP: '+$fallback+'.zip')
        }
        catch { Write-Warning ('Temporary fallback evidence also failed: '+$_.Exception.Message) }
    }
    Write-Host ('EWELD size-factor no-fit launcher exit code: ' + [int]$exitCode)
}
exit ([int]$exitCode)
