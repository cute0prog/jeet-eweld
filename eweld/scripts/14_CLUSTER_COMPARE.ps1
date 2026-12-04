[CmdletBinding()]
param([string]$Root='D:\jeet_eweld')
Set-StrictMode -Version Latest
$ErrorActionPreference='Stop'
$exitCode=1
$paths=$null
$logDir=$null
$pointerPath=$null
$pointerBefore=$null
$savedEnvironment=@{}
$environmentChanged=$false
$locationChanged=$false
$report=[ordered]@{schema='JEET_EWELD_CLUSTER_COMPARE_LAUNCHER_V1';started_utc=[DateTime]::UtcNow.ToString('o');root=$Root;scope='CLUSTERING_REVIEW_ONLY';status='STARTING';python_exit_code=$null;preparation_pointer_before=$null;preparation_pointer_after=$null;preparation_pointer_unchanged=$null;error=$null;final_exit_code=1}
function Read-PreparationPointerSnapshot([string]$Path) {
    Assert-NoReparse $Path
    if (-not (Test-Path -LiteralPath $Path)) { return [pscustomobject]@{exists=$false;sha256=$null} }
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { throw ('Preparation pointer is not a file: '+$Path) }
    return [pscustomobject]@{exists=$true;sha256=(Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()}
}
try {
    . (Join-Path $PSScriptRoot '..\..\tools\COMMON.ps1')
    $paths=Assert-InstalledRoot $Root $PSScriptRoot
    $report.root=$paths.Root
    $runId=[DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')+'_'+[Guid]::NewGuid().ToString('N')
    $logDir=Join-Path $paths.Local ('logs\cluster_compare_'+$runId)
    Assert-NoReparse $logDir
    [IO.Directory]::CreateDirectory($logDir) | Out-Null
    $python=Get-PortablePython $paths.Root ''
    $report.python=$python
    $cli=Join-Path $paths.Root 'eweld\code\jeet_cluster_review\cli.py'
    if (-not (Test-Path -LiteralPath $cli -PathType Leaf)) { throw ('Clustering review CLI is absent: '+$cli) }
    Assert-NoReparse $cli
    $pointerPath=Join-Path $paths.Local 'CURRENT_PREPARATION.json'
    $pointerBefore=Read-PreparationPointerSnapshot $pointerPath
    $report.preparation_pointer_before=$pointerBefore
    $environment=[ordered]@{
        PYTHONPATH=(Join-Path $paths.Root 'eweld\code');PYTHONUTF8='1';PYTHONIOENCODING='utf-8';
        PYTHONDONTWRITEBYTECODE='1';PYTHONNOUSERSITE='1';PYTHONHASHSEED='0';
        OMP_NUM_THREADS='1';OPENBLAS_NUM_THREADS='1';MKL_NUM_THREADS='1';NUMEXPR_NUM_THREADS='1';
        VECLIB_MAXIMUM_THREADS='1';BLIS_NUM_THREADS='1';CUDA_VISIBLE_DEVICES='-1'
    }
    foreach ($key in $environment.Keys) { $savedEnvironment[$key]=[Environment]::GetEnvironmentVariable($key,'Process') }
    $environmentChanged=$true
    foreach ($key in $environment.Keys) { [Environment]::SetEnvironmentVariable($key,[string]$environment[$key],'Process') }
    $report.process_environment=$environment
    Push-Location -LiteralPath $paths.Root
    $locationChanged=$true
    Write-Host ('CLUSTERING_REVIEW_ONLY | Root='+$paths.Root+' | CPU threads=1')
    Write-Host ('Launcher logs: '+$logDir)
    $arguments=@('-B','-u','-m','jeet_cluster_review.cli','--root',$paths.Root)
    $report.arguments=$arguments
    # COMMON captures the native exit immediately, without declaring a local LASTEXITCODE.
    $nativeCode=Invoke-LoggedExternal -Executable $python -Arguments $arguments -LogPath (Join-Path $logDir 'CONSOLE.txt')
    $exitCode=[int]$nativeCode
    $report.python_exit_code=$exitCode
    if ($exitCode -ne 0) { throw ('Clustering CLI exited with code '+$exitCode+'. See CONSOLE.txt and any returned result ZIP.') }
    $report.status='CLUSTER_REVIEW_COMPLETE'
}
catch {
    $report.status='FAILED'
    $report.error=$_.Exception.Message
    if ($exitCode -eq 0) { $exitCode=1 }
    Write-Error $_ -ErrorAction Continue
}
finally {
    if ($locationChanged) {
        try { Pop-Location } catch { if (-not $report.error) {$report.error=$_.Exception.Message};if ($exitCode -eq 0) {$exitCode=1};Write-Warning 'Could not restore the previous working directory.' }
    }
    if ($environmentChanged) {
        foreach ($key in $savedEnvironment.Keys) {
            try { [Environment]::SetEnvironmentVariable($key,$savedEnvironment[$key],'Process') } catch { if (-not $report.error) {$report.error=$_.Exception.Message};if ($exitCode -eq 0) {$exitCode=1};Write-Warning ('Could not restore process environment variable: '+$key) }
        }
    }
    if ($null -ne $pointerBefore -and $pointerPath) {
        try {
            $after=Read-PreparationPointerSnapshot $pointerPath
            $report.preparation_pointer_after=$after
            $report.preparation_pointer_unchanged=($pointerBefore.exists -eq $after.exists -and $pointerBefore.sha256 -eq $after.sha256)
            if (-not $report.preparation_pointer_unchanged) {
                if (-not $report.error) { $report.error='CURRENT_PREPARATION.json changed; inspect the audit before proceeding.' }
                if ($exitCode -eq 0) { $exitCode=1 }
                Write-Error 'Preparation pointer changed; no automatic restoration was attempted.' -ErrorAction Continue
            }
        }
        catch { if (-not $report.error) {$report.error=$_.Exception.Message};if ($exitCode -eq 0) {$exitCode=1};Write-Error $_ -ErrorAction Continue }
    }
    if ($exitCode -ne 0) { $report.status='FAILED' }
    $report.finished_utc=[DateTime]::UtcNow.ToString('o')
    $report.final_exit_code=[int]$exitCode
    if ($logDir) {
        try {
            $utf8=New-Object Text.UTF8Encoding($false)
            $console=Join-Path $logDir 'CONSOLE.txt'
            if (-not (Test-Path -LiteralPath $console -PathType Leaf)) { [IO.File]::WriteAllText($console,'Python did not start; inspect LAUNCHER_SUMMARY.json.'+"`r`n",$utf8) }
            Write-AtomicJson (Join-Path $logDir 'LAUNCHER_SUMMARY.json') $report
            Write-Host ('Launcher summary: '+(Join-Path $logDir 'LAUNCHER_SUMMARY.json'))
        }
        catch { if ($exitCode -eq 0) {$exitCode=1};Write-Warning ('Launcher summary could not be written: '+$_.Exception.Message) }
    }
    Write-Host ('EWELD clustering launcher exit code: '+[int]$exitCode)
}
exit ([int]$exitCode)
