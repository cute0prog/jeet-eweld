[CmdletBinding()]
param([string]$Root='D:\jeet_eweld',[string]$PythonExe)
$ErrorActionPreference='Stop'
$primaryCode=0
$failedStage=''
$exportCode=1
$child=$null
$paths=$null
$records=New-Object System.Collections.Generic.List[object]
function Invoke-PrepChild([string]$FileName) {
    $file=Join-Path $PSScriptRoot $FileName
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw ('Required preparation script is absent: '+$FileName) }
    $arguments=@('-NoProfile','-NonInteractive','-File',$file,'-Root',$Root)
    if ($PythonExe) { $arguments+=@('-PythonExe',$PythonExe) }
    Write-Host ('PREP START '+$FileName)
    $started=[DateTime]::UtcNow.ToString('o')
    $old=$ErrorActionPreference
    $oldConsoleEncoding=[Console]::OutputEncoding
    try {
        $ErrorActionPreference='Continue'
        [Console]::OutputEncoding=New-Object Text.UTF8Encoding($false)
        # Native commands update the global automatic variable; avoid a local shadow.
        $global:LASTEXITCODE=255
        & $child @arguments | Out-Host
        $code=[int]$global:LASTEXITCODE
    }
    finally { $ErrorActionPreference=$old;[Console]::OutputEncoding=$oldConsoleEncoding }
    $records.Add([pscustomobject]@{script=$FileName;started_utc=$started;ended_utc=[DateTime]::UtcNow.ToString('o');exit_code=$code})
    Write-Host ('PREP END '+$FileName+' | exit='+$code)
    return $code
}
try {
    . (Join-Path $PSScriptRoot '..\..\tools\COMMON.ps1')
    $paths=Assert-InstalledRoot $Root $PSScriptRoot
    $child=Join-Path $PSHOME 'powershell.exe'
    if (-not (Test-Path -LiteralPath $child -PathType Leaf)) { $child=Join-Path $PSHOME 'pwsh.exe' }
    if (-not (Test-Path -LiteralPath $child -PathType Leaf)) { throw 'This launcher requires an installed Windows PowerShell host.' }
    $stages=@('01_PREFLIGHT.ps1','12_SELFTEST.ps1','02_INVENTORY.ps1','03_PREPARE.ps1','04_MODEL_PROBE.ps1','05_STATUS.ps1')
    foreach ($stage in $stages) {
        $failedStage=$stage
        $code=Invoke-PrepChild $stage
        if ($code -ne 0) { $primaryCode=$code;break }
        $failedStage=''
    }
}
catch {
    if ($primaryCode -eq 0) { $primaryCode=1 }
    if (-not $failedStage) { $failedStage='launcher setup' }
    Write-Error $_ -ErrorAction Continue
}
finally {
    # Export is attempted exactly once after success or failure. It must never
    # hide an earlier failing stage's exit code, and it never launches training.
    try {
        if (-not $child -or -not (Test-Path -LiteralPath $child -PathType Leaf)) { throw 'The PowerShell host is unavailable; report export could not be started.' }
        $exportCode=Invoke-PrepChild '06_EXPORT.ps1'
    }
    catch { $exportCode=1;Write-Error $_ -ErrorAction Continue }
}
$finalCode=$primaryCode
if ($finalCode -eq 0 -and $exportCode -ne 0) { $finalCode=$exportCode;$failedStage='06_EXPORT.ps1' }
try {
    if ($null -eq $paths) { throw 'Root could not be resolved for the launcher summary.' }
    $summary=Join-Path $paths.Local ('logs\prep_launcher_'+[DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')+'_'+[Guid]::NewGuid().ToString('N')+'.json')
    Write-AtomicJson $summary ([ordered]@{schema='JEET_EWELD_SEPARATE_PREP_LAUNCH_V2';scope='PREPARATION_ONLY';
        original_stage_exit=$primaryCode;export_exit=$exportCode;final_exit=$finalCode;failed_stage=$failedStage;
        stages=$records.ToArray();training_executed=$false;git_push_performed=$false;package_installation_performed=$false;
        at_utc=[DateTime]::UtcNow.ToString('o')})
    Write-Host ('Launcher summary: '+$summary)
}
catch {
    Write-Warning ('Launcher summary could not be saved: '+$_.Exception.Message)
    if ($finalCode -eq 0) { $finalCode=1;$failedStage='launcher summary' }
}
Write-Host ('PREPARATION_ONLY | original_exit='+$primaryCode+' | export_exit='+$exportCode+' | final_exit='+$finalCode)
if ($failedStage) { Write-Host ('Stopped stage: '+$failedStage) }
Write-Host 'This command does not execute model training, Git Save/Push, or package installation.'
exit $finalCode
