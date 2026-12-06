[CmdletBinding()]
param(
    [ValidateSet('Inspect','Shape','Smoke','Freeze','TrainDev','Calibrate','Evaluate','RunAll','Resume','Status','Export','PackTransfer','VerifyTransfer','RestoreTransfer','SelfTest')]
    [string]$Action = 'Status',
    [string]$Root = 'D:\jeet_eweld',
    [string]$Models = '',
    [string]$Seeds = '',
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$')]
    [string]$Revision = 'main_v1',
    [ValidateRange(0,2147483647)]
    [int]$JobLimit = 0,
    [string]$Destination = '',
    [string]$Bundle = '',
    [string]$ReuseRoot = ''
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$exitCode = 1
$paths = $null
$logDir = $null
$commonLoaded = $false
$locationChanged = $false
$environmentChanged = $false
$savedEnvironment = @{}
$runId = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ') + '_' + [Guid]::NewGuid().ToString('N')
$utf8 = New-Object System.Text.UTF8Encoding($false)
$report = [ordered]@{
    schema='JEET_EWELD_K3_8MODEL_CONCURRENT_LAUNCHER_V1'
    gpu_execution_policy='CONCURRENT_ALLOWED_NO_EXCLUSIVE_GPU_LEASE'
    other_gpu_process_inspection_performed=$false
    same_workspace_lock_retained=$true
    started_utc=[DateTime]::UtcNow.ToString('o')
    root=$Root
    action=$Action
    revision=$Revision
    models_requested=$Models
    seeds_requested=$Seeds
    job_limit=$JobLimit
    status='STARTING'
    native_parser='NOT_RUN'
    python_started=$false
    python_exit_code=$null
    error=$null
    evidence_error=$null
    final_exit_code=1
}

function Assert-LaunchNoReparse([string]$Path) {
    $current = [IO.Path]::GetFullPath($Path)
    while ($current) {
        if (Test-Path -LiteralPath $current) {
            $item = Get-Item -LiteralPath $current -Force
            if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) { throw ('Reparse point is not accepted for launcher writes: ' + $current) }
        }
        $parent = [IO.Path]::GetDirectoryName($current)
        if (-not $parent -or $parent -eq $current) { break }
        $current = $parent
    }
}

function Invoke-ForecastLoggedNative([string]$Executable, [string[]]$Arguments, [string]$LogPath) {
    $oldPreference = $ErrorActionPreference
    $oldConsoleEncoding = [Console]::OutputEncoding
    $writer = New-Object System.IO.StreamWriter($LogPath, $false, $utf8)
    $startFailure = $false
    $code = $null
    try {
        $ErrorActionPreference = 'Continue'
        [Console]::OutputEncoding = $utf8
        & $Executable @Arguments 2>&1 | ForEach-Object {
            if ($_ -is [Management.Automation.ErrorRecord]) {
                if ($_.FullyQualifiedErrorId -eq 'NativeCommandFailed' -or
                    $_.Exception -is [Management.Automation.ApplicationFailedException] -or
                    $_.Exception -is [Management.Automation.CommandNotFoundException]) {
                    $startFailure = $true
                }
            }
            $line = $_.ToString()
            $writer.WriteLine($line)
            $writer.Flush()
            Write-Host $line
        }
        # Capture immediately. Do not declare a local LASTEXITCODE or infer success
        # from a stale code when PowerShell could not start the executable.
        $code = $LASTEXITCODE
    }
    finally {
        $writer.Dispose()
        $ErrorActionPreference = $oldPreference
        [Console]::OutputEncoding = $oldConsoleEncoding
    }
    if ($startFailure) { throw 'PowerShell could not start the owned Python executable. The previous native exit code was not used as success.' }
    if ($null -eq $code) { throw 'No native process exit code was captured. Inspect CONSOLE.txt.' }
    return [int]$code
}

try {
    if ($env:OS -ne 'Windows_NT') { throw 'Run this launcher in Windows PowerShell on the EWELD computer.' }
    $common = Join-Path $PSScriptRoot '..\..\tools\COMMON.ps1'
    Assert-LaunchNoReparse $common
    if (-not (Test-Path -LiteralPath $common -PathType Leaf)) { throw ('Installed EWELD COMMON.ps1 is absent: ' + $common) }
    $tokens = $null
    $errors = $null
    [Management.Automation.Language.Parser]::ParseFile($common, [ref]$tokens, [ref]$errors) | Out-Null
    if (@($errors).Count -ne 0) { throw ('COMMON.ps1 parser errors: ' + (($errors | ForEach-Object {$_.Message}) -join '; ')) }
    . $common
    $commonLoaded = $true
    $paths = Assert-InstalledRoot $Root $PSScriptRoot
    $report.root = $paths.Root
    $logDir = Join-Path $paths.Local ('logs\forecast_k3_8model_concurrent_' + $runId)
    Assert-NoReparse $logDir
    [IO.Directory]::CreateDirectory($logDir) | Out-Null
    $python = Get-PortablePython $paths.Root ''
    $report.python = $python
    $codeRoot = Join-Path $paths.Root 'eweld\code'
    $cli = Join-Path $codeRoot 'jeet_forecast_v1\cli.py'
    Assert-NoReparse $cli
    if (-not (Test-Path -LiteralPath $cli -PathType Leaf)) { throw ('Forecast CLI is absent: ' + $cli) }
    $tokens = $null
    $errors = $null
    [Management.Automation.Language.Parser]::ParseFile($PSCommandPath, [ref]$tokens, [ref]$errors) | Out-Null
    if (@($errors).Count -ne 0) { throw 'The installed forecast launcher failed its native parser check.' }
    $report.native_parser = 'PASS'

    $actionMap = @{
        Inspect='inspect'; Shape='shape'; Smoke='smoke'; Freeze='freeze'
        TrainDev='train_dev'; Calibrate='calibrate'; Evaluate='evaluate'; RunAll='run_all'
        Resume='resume'; Status='status'; Export='export'; PackTransfer='pack_transfer'; VerifyTransfer='verify_transfer'
        RestoreTransfer='restore_transfer'; SelfTest='selftest'
    }
    $adapter = Join-Path $PSScriptRoot 'FORECAST_CONCURRENT_V1.py'
    Assert-NoReparse $adapter
    if (-not (Test-Path -LiteralPath $adapter -PathType Leaf)) { throw ('Concurrent execution adapter is absent: ' + $adapter) }
    $report.adapter = $adapter
    $report.adapter_sha256 = (Get-FileHash -LiteralPath $adapter -Algorithm SHA256).Hash.ToLowerInvariant()
    $arguments = @('-B','-u',$adapter,'--root',$paths.Root,'--action',$actionMap[$Action],'--revision',$Revision)
    if ($Models) {
        $modelNames = @($Models.Split(',') | ForEach-Object {$_.Trim().ToLowerInvariant()})
        $allowedModels = @('dlinear','nlinear','tide','tsmixer','itransformer','patchtst','nbeats','nhits')
        if (@($modelNames | Where-Object {$_ -notin $allowedModels}).Count -ne 0 -or @($modelNames | Select-Object -Unique).Count -ne $modelNames.Count) { throw 'Models must be a comma-separated subset of the eight model names, without duplicates.' }
        $arguments += @('--models',($modelNames -join ','))
    }
    if ($Seeds) {
        $seedNames = @($Seeds.Split(',') | ForEach-Object {$_.Trim()})
        if (@($seedNames | Where-Object {$_ -notin @('42','123','777')}).Count -ne 0 -or @($seedNames | Select-Object -Unique).Count -ne $seedNames.Count) { throw 'Seeds must be a comma-separated subset of 42,123,777, without duplicates.' }
        $arguments += @('--seeds',($seedNames -join ','))
    }
    if ($JobLimit -gt 0) { $arguments += @('--job-limit',([string]$JobLimit)) }
    if ($Destination) { $arguments += @('--destination',(Get-FullLocalPath $Destination 'Destination')) }
    if ($Bundle) { $arguments += @('--bundle',(Get-FullLocalPath $Bundle 'Bundle')) }
    if ($ReuseRoot) { $arguments += @('--reuse-root',(Get-FullLocalPath $ReuseRoot 'ReuseRoot')) }
    if ($Action -eq 'PackTransfer' -and -not $Destination) { throw 'PackTransfer requires -Destination with the new transfer bundle location.' }
    if ($Action -eq 'VerifyTransfer' -and -not $Bundle) { throw 'VerifyTransfer requires -Bundle with the saved transfer bundle path.' }
    if ($Action -eq 'RestoreTransfer' -and -not $Bundle) { throw 'RestoreTransfer requires -Bundle and restores only the installed -Root; existing differing files are never overwritten.' }

    $environment = [ordered]@{
        PYTHONPATH=$codeRoot; PYTHONUTF8='1'; PYTHONIOENCODING='utf-8'
        PYTHONDONTWRITEBYTECODE='1'; PYTHONNOUSERSITE='1'; PYTHONHASHSEED='0'
        OMP_NUM_THREADS='1'; OPENBLAS_NUM_THREADS='1'; MKL_NUM_THREADS='1'; NUMEXPR_NUM_THREADS='1'
        VECLIB_MAXIMUM_THREADS='1'; BLIS_NUM_THREADS='1'
    }
    foreach ($key in $environment.Keys) { $savedEnvironment[$key] = [Environment]::GetEnvironmentVariable($key, 'Process') }
    $environmentChanged = $true
    foreach ($key in $environment.Keys) { [Environment]::SetEnvironmentVariable($key, [string]$environment[$key], 'Process') }
    $report.process_environment = $environment
    $report.arguments = $arguments
    Push-Location -LiteralPath $codeRoot
    $locationChanged = $true
    Write-Host ('[' + [DateTime]::UtcNow.ToString('o') + '] EWELD K3 8MODEL | Action=' + $Action + ' | Root=' + $paths.Root + ' | Revision=' + $Revision)
    Write-Host ('Launcher logs: ' + $logDir)
    Write-Host 'GPU concurrency allowed: this launcher does not inspect other GPU processes or acquire a cross-project GPU mutex.'
    Write-Host 'The original coordinator retains the EWELD workspace lock, frozen scientific identity, and completion checks.'
    $report.python_started = $true
    $nativeCode = Invoke-ForecastLoggedNative -Executable $python -Arguments $arguments -LogPath (Join-Path $logDir 'CONSOLE.txt')
    $exitCode = [int]$nativeCode
    $report.python_exit_code = $exitCode
    if ($exitCode -eq 2) {
        $report.status = 'PARTIAL_PLAN'
        Write-Host 'PARTIAL (exit=2): the full experiment plan is incomplete. Inspect the result report for remaining jobs or individual failures.'
        Write-Host 'Verified completed states remain available for Resume. Exit 2 is preserved for automation.'
    }
    elseif ($exitCode -ne 0) { throw ('Forecast CLI exited with code ' + $exitCode + '. Inspect CONSOLE.txt and the result/evidence ZIP printed by the CLI.') }
    else { $report.status = 'ACTION_RETURNED_ZERO' }
}
catch {
    $report.status = 'FAILED_OR_INTERRUPTED'
    $report.error = $_.Exception.Message
    if ($exitCode -eq 0 -or $exitCode -eq 2) { $exitCode = 1 }
    Write-Error $_ -ErrorAction Continue
}
finally {
    if ($locationChanged) {
        try { Pop-Location }
        catch { if (-not $report.error) { $report.error=$_.Exception.Message }; if ($exitCode -eq 0 -or $exitCode -eq 2) {$exitCode=1}; Write-Warning 'Could not restore the previous working directory.' }
    }
    if ($environmentChanged) {
        foreach ($key in $savedEnvironment.Keys) {
            try { [Environment]::SetEnvironmentVariable($key, $savedEnvironment[$key], 'Process') }
            catch { if (-not $report.error) {$report.error=$_.Exception.Message}; if ($exitCode -eq 0 -or $exitCode -eq 2) {$exitCode=1}; Write-Warning ('Could not restore the process variable: ' + $key) }
        }
    }
    if ($exitCode -ne 0 -and $exitCode -ne 2) { $report.status='FAILED_OR_INTERRUPTED' }
    $report.finished_utc = [DateTime]::UtcNow.ToString('o')
    $report.final_exit_code = [int]$exitCode
    try {
        if (-not $logDir) {
            $logDir = Join-Path ([IO.Path]::GetTempPath()) ('JEET_EWELD_CONCURRENT_BOOTSTRAP\' + $runId)
        }
        Assert-LaunchNoReparse $logDir
        [IO.Directory]::CreateDirectory($logDir) | Out-Null
        $consolePath = Join-Path $logDir 'CONSOLE.txt'
        if (-not (Test-Path -LiteralPath $consolePath -PathType Leaf)) { [IO.File]::WriteAllText($consolePath, 'Python did not complete a logged launch; inspect LAUNCHER_SUMMARY.json.' + "`r`n", $utf8) }
        $summaryPath = Join-Path $logDir 'LAUNCHER_SUMMARY.json'
        if ($commonLoaded) { Write-AtomicJson $summaryPath $report }
        else { [IO.File]::WriteAllText($summaryPath, ($report | ConvertTo-Json -Depth 30) + "`n", $utf8) }
        Write-Host ('Launcher summary: ' + $summaryPath)
        if ($exitCode -ne 0 -and $exitCode -ne 2) {
            Add-Type -AssemblyName System.IO.Compression.FileSystem
            $zip = Join-Path (Split-Path -Parent $logDir) ('JEET_EWELD_K3_8MODEL_CONCURRENT_LAUNCH_FAILURE_' + $runId + '.zip')
            [IO.Compression.ZipFile]::CreateFromDirectory($logDir, $zip, [IO.Compression.CompressionLevel]::Optimal, $false)
            Write-Host ('Launcher evidence ZIP (diagnostics only): ' + $zip)
            Write-Host ('SHA256: ' + (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLowerInvariant())
        }
    }
    catch {
        $report.evidence_error = $_.Exception.Message
        $report.status = 'LAUNCHER_EVIDENCE_FAILED'
        if ($exitCode -eq 0 -or $exitCode -eq 2) { $exitCode = 1 }
        $report.final_exit_code = [int]$exitCode
        try { [IO.File]::WriteAllText((Join-Path $logDir 'LAUNCHER_EVIDENCE_FAILURE.json'), ($report | ConvertTo-Json -Depth 30) + "`n", $utf8) } catch {}
        Write-Warning ('Launcher evidence could not be completed. Preserved log directory: ' + $logDir)
        Write-Host ('Evidence error: ' + $report.evidence_error)
    }
    Write-Host ('EWELD concurrent forecast launcher exit code: ' + [int]$exitCode)
}
exit ([int]$exitCode)
