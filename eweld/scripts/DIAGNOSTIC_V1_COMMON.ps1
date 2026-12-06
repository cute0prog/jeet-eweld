# Shared functions for the add-only EWELD diagnostic launchers. Windows PowerShell 5.1.
Set-StrictMode -Version Latest

function Assert-DiagnosticNoReparse([string]$Path) {
    $current = [IO.Path]::GetFullPath($Path)
    while ($current) {
        if (Test-Path -LiteralPath $current) {
            $item = Get-Item -LiteralPath $current -Force
            if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw ('Reparse point is not accepted for diagnostic reads/writes: ' + $current)
            }
        }
        $parent = [IO.Path]::GetDirectoryName($current)
        if (-not $parent -or $parent -eq $current) { break }
        $current = $parent
    }
}

function Get-DiagnosticRoot([string]$Root) {
    if ($Root -notmatch '^[A-Za-z]:[\\/]') { throw 'Root must be an absolute local drive path, for example D:\jeet_eweld.' }
    $value = [IO.Path]::GetFullPath($Root).TrimEnd([IO.Path]::DirectorySeparatorChar)
    Assert-DiagnosticNoReparse $value
    if (-not (Test-Path -LiteralPath $value -PathType Container)) { throw ('Existing EWELD workspace not found: ' + $value) }
    return $value
}

function Test-DiagnosticPowerShellParser([string[]]$Files) {
    $count = 0
    foreach ($file in $Files) {
        $tokens = $null
        $errors = $null
        [Management.Automation.Language.Parser]::ParseFile($file, [ref]$tokens, [ref]$errors) | Out-Null
        if (@($errors).Count -ne 0) {
            throw ('PowerShell parser failed: ' + $file + ' | ' + (($errors | ForEach-Object { $_.Message }) -join '; '))
        }
        $count++
    }
    Write-Host ('Native PowerShell parser PASS: ' + $count + ' scripts.')
}

function Invoke-DiagnosticLoggedNative([string]$Executable, [string[]]$Arguments, [string]$LogPath) {
    $utf8 = New-Object System.Text.UTF8Encoding($false)
    $previousPreference = $ErrorActionPreference
    $previousEncoding = [Console]::OutputEncoding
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
        $code = $LASTEXITCODE
    }
    finally {
        $writer.Dispose()
        $ErrorActionPreference = $previousPreference
        [Console]::OutputEncoding = $previousEncoding
    }
    if ($startFailure) { throw 'PowerShell could not start the owned Python executable; a stale exit code was not accepted.' }
    if ($null -eq $code) { throw 'No native Python exit code was captured.' }
    return [int]$code
}

function Write-DiagnosticUniqueJson([string]$Path, $Value) {
    $bytes = (New-Object System.Text.UTF8Encoding($false)).GetBytes(($Value | ConvertTo-Json -Depth 30) + "`n")
    for ($attempt = 0; $attempt -lt 5; $attempt++) {
        $stream = $null
        try {
            Assert-DiagnosticNoReparse $Path
            $stream = New-Object System.IO.FileStream($Path, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::Read)
            $stream.Write($bytes, 0, $bytes.Length)
            $stream.Flush($true)
            return
        }
        catch {
            if (Test-Path -LiteralPath $Path) { throw }
            if ($attempt -eq 4) { throw }
            Start-Sleep -Milliseconds (200 * ($attempt + 1))
        }
        finally { if ($null -ne $stream) { $stream.Dispose() } }
    }
}

function Complete-DiagnosticLauncher([string]$LogDir, $Report) {
    Assert-DiagnosticNoReparse $LogDir
    [IO.Directory]::CreateDirectory($LogDir) | Out-Null
    $summary = Join-Path $LogDir 'LAUNCHER_SUMMARY.json'
    Write-DiagnosticUniqueJson $summary $Report
    Write-Host ('Launcher summary: ' + $summary)
    if ([int]$Report.final_exit_code -ne 0) {
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $zip = $LogDir + '.zip'
        Assert-DiagnosticNoReparse $zip
        if (Test-Path -LiteralPath $zip) { throw ('Refusing to replace launcher evidence: ' + $zip) }
        [IO.Compression.ZipFile]::CreateFromDirectory($LogDir, $zip, [IO.Compression.CompressionLevel]::Optimal, $false)
        Write-Host ('Launcher evidence ZIP (diagnostics only): ' + $zip)
        Write-Host ('SHA256: ' + (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLowerInvariant())
    }
}

function Invoke-JeetDiagnosticAction {
    param(
        [string]$Root,
        [string]$Action,
        [string]$LauncherScript,
        [string]$SourceRun = '',
        [int]$ChunkOrigins = 32,
        [string]$Membership = ''
    )
    $ErrorActionPreference = 'Stop'
    $runId = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ') + '_' + [Guid]::NewGuid().ToString('N')
    $exitCode = 1
    $logDir = Join-Path ([IO.Path]::GetTempPath()) ('JEET_EWELD_DIAGNOSTIC_BOOTSTRAP\' + $runId)
    $savedEnvironment = @{}
    $changedEnvironment = $false
    $report = [ordered]@{
        schema='JEET_EWELD_DIAGNOSTIC_LAUNCHER_V1'; started_utc=[DateTime]::UtcNow.ToString('o')
        root=$Root; action=$Action; scope='NOFIT_DIAGNOSTIC_OR_K5_PLAN_ONLY'
        source_run_requested=$SourceRun; membership_requested=$Membership; chunk_origins=$ChunkOrigins
        fit_requested=$false; predict_requested=$false; gpu_process_inspection_requested=$false
        cross_project_gpu_mutex_requested=$false; workspace_lock_owner='verified installed jeet_portable.common in Python'
        native_parser='NOT_RUN'; python_started=$false; python_exit_code=$null
        status='STARTING'; error=$null; final_exit_code=1
    }
    try {
        if ($env:OS -ne 'Windows_NT') { throw 'Run this entry point in Windows PowerShell on the EWELD PC.' }
        $resolved = Get-DiagnosticRoot $Root
        $report.root = $resolved
        $scriptsDir = Join-Path $resolved 'eweld\scripts'
        $expected = [IO.Path]::GetFullPath((Join-Path $scriptsDir ([IO.Path]::GetFileName($LauncherScript))))
        if (-not $expected.Equals([IO.Path]::GetFullPath($LauncherScript), [StringComparison]::OrdinalIgnoreCase)) {
            throw ('The installed launcher must belong to the selected Root: ' + $expected)
        }
        $helper = Join-Path $scriptsDir 'DIAGNOSTIC_V1_COMMON.ps1'
        Test-DiagnosticPowerShellParser @($LauncherScript, $helper)
        $report.native_parser = 'PASS'
        $logDir = Join-Path $resolved ('.local\logs\diagnostic_k5_v1_' + $runId)
        Assert-DiagnosticNoReparse $logDir
        [IO.Directory]::CreateDirectory($logDir) | Out-Null
        $python = Join-Path $resolved 'eweld\.venv_paper310\Scripts\python.exe'
        Assert-DiagnosticNoReparse $python
        if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw ('Dedicated EWELD Python is absent: ' + $python) }
        $codeRoot = Join-Path $resolved 'eweld\code'
        $cli = Join-Path $codeRoot 'jeet_diagnostic_v1\cli.py'
        Assert-DiagnosticNoReparse $cli
        if (-not (Test-Path -LiteralPath $cli -PathType Leaf)) { throw ('Diagnostic CLI is absent; run 00_INSTALL.ps1 first: ' + $cli) }
        $arguments = @('-B','-u','-m','jeet_diagnostic_v1.cli','--root',$resolved,'--action',$Action)
        if ($SourceRun) { $arguments += @('--source-run',$SourceRun) }
        if ($Action -ne 'k5_plan') { $arguments += @('--chunk-origins',([string]$ChunkOrigins)) }
        if ($Membership) { $arguments += @('--membership',$Membership) }
        $environment = [ordered]@{
            PYTHONPATH=$codeRoot; PYTHONUTF8='1'; PYTHONIOENCODING='utf-8'; PYTHONDONTWRITEBYTECODE='1'
            PYTHONNOUSERSITE='1'; OMP_NUM_THREADS='1'; OPENBLAS_NUM_THREADS='1'; MKL_NUM_THREADS='1'
            NUMEXPR_NUM_THREADS='1'; VECLIB_MAXIMUM_THREADS='1'; BLIS_NUM_THREADS='1'
        }
        foreach ($key in $environment.Keys) { $savedEnvironment[$key] = [Environment]::GetEnvironmentVariable($key, 'Process') }
        $changedEnvironment = $true
        foreach ($key in $environment.Keys) { [Environment]::SetEnvironmentVariable($key, [string]$environment[$key], 'Process') }
        $report.python = $python
        $report.arguments = $arguments
        $report.python_started = $true
        Write-Host ('[' + [DateTime]::UtcNow.ToString('o') + '] NOFIT DIAGNOSTIC / K5 PLAN | Action=' + $Action + ' | Root=' + $resolved)
        Write-Host ('Launcher logs: ' + $logDir)
        Write-Host 'No model fit, new model prediction, GPU process check, or K5 training is requested by this launcher.'
        $exitCode = Invoke-DiagnosticLoggedNative -Executable $python -Arguments $arguments -LogPath (Join-Path $logDir 'CONSOLE.txt')
        $report.python_exit_code = [int]$exitCode
        if ($exitCode -eq 0) { $report.status='ACTION_RETURNED_ZERO' }
        elseif ($exitCode -eq 2) { $report.status='INCOMPLETE_OR_INPUT_REVIEW_REQUIRED'; Write-Warning 'The action reported incomplete evidence or required inputs. Inspect the result ZIP; no automatic training was started.' }
        else { $report.status='FAILED'; Write-Warning ('Diagnostic CLI returned exit ' + $exitCode + '. Inspect the result and launcher evidence.') }
    }
    catch {
        $report.status='FAILED'
        $report.error=$_.Exception.Message
        if ($exitCode -eq 0) { $exitCode=1 }
        Write-Error $_ -ErrorAction Continue
    }
    finally {
        if ($changedEnvironment) {
            foreach ($key in $savedEnvironment.Keys) {
                try { [Environment]::SetEnvironmentVariable($key, $savedEnvironment[$key], 'Process') }
                catch { Write-Warning ('Could not restore process variable ' + $key); if ($exitCode -eq 0) { $exitCode=1 } }
            }
        }
        $report.finished_utc=[DateTime]::UtcNow.ToString('o')
        $report.final_exit_code=[int]$exitCode
        try { Complete-DiagnosticLauncher $logDir $report }
        catch { Write-Warning ('Launcher evidence could not be completed: ' + $_.Exception.Message); Write-Host ('Preserved log folder: ' + $logDir); if ($exitCode -eq 0) { $exitCode=1 } }
        Write-Host ('EWELD diagnostic launcher exit code: ' + [int]$exitCode)
    }
    return [int]$exitCode
}
