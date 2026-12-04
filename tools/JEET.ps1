[CmdletBinding()]
param(
    [ValidateSet('Status','GitSetup','CreateEnv','ImportInputs','Preflight','Prepare','ModelProbe','RunPrep','Selftest','Report','Save','Push','Pull','Export','Verify','Import')][string]$Action='Status',
    [string]$Root='D:\jeet_eweld',[string]$PythonExe,[string]$BasePython,
    [string]$SourceInputs,[string]$Destination,[string]$BundleRoot,[switch]$IncludePrepared,
    [string]$Message='Update EWELD separate workspace',[string]$AuthorName,[string]$AuthorEmail,[switch]$NonInteractive,[switch]$ResumeEnvironment
)
$ErrorActionPreference='Stop'
$workspaceWriteLock=$null
try {
    . (Join-Path $PSScriptRoot 'COMMON.ps1')
    $paths=Get-PortablePaths $Root
    $actual=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..')).TrimEnd('\')
    if (-not $actual.Equals($paths.Root,[StringComparison]::OrdinalIgnoreCase)) { throw 'Run tools\JEET.ps1 inside the selected EWELD Root.' }
    if ($Action -eq 'GitSetup') { Assert-ExpectedRepository $paths.Root -AllowMissingExpectedRemote;$workspaceWriteLock=Enter-WorkspaceWriteLock $paths.Root 'GitSetup';Initialize-ExpectedRepository $paths.Root;Write-Host 'EWELD Git binding recorded for this clone.';exit 0 }
    Assert-ExpectedRepository $paths.Root
    $mapping=@{Status='09_GIT.ps1';Save='09_GIT.ps1';Push='09_GIT.ps1';Pull='09_GIT.ps1';CreateEnv='11_CREATE_ENV.ps1';
        ImportInputs='13_IMPORT_INPUTS.ps1';Preflight='01_PREFLIGHT.ps1';Prepare='03_PREPARE.ps1';ModelProbe='04_MODEL_PROBE.ps1';
        RunPrep='00_RUN_PREP.ps1';Selftest='12_SELFTEST.ps1';Report='06_EXPORT.ps1';Export='07_PACK_TRANSFER.ps1';
        Verify='08_VERIFY_TRANSFER.ps1';Import='10_RESTORE_TRANSFER.ps1'}
    $script=Join-Path $paths.Root ('eweld\scripts\'+$mapping[$Action])
    $child=Join-Path $PSHOME 'powershell.exe'
    if (-not (Test-Path -LiteralPath $child -PathType Leaf)) { $child=Join-Path $PSHOME 'pwsh.exe' }
    if (-not (Test-Path -LiteralPath $child -PathType Leaf)) { throw 'A Windows PowerShell host is required.' }
    $arguments=@('-NoProfile','-File',$script,'-Root',$paths.Root)
    if ($Action -in @('Status','Save','Push','Pull')) {
        $arguments+=@('-Action',$Action)
        if ($Action -eq 'Save') {
            foreach ($identity in @($AuthorName,$AuthorEmail)) { if ($identity -and ($identity -match "[`r`n]" -or $identity.Contains([char]34))) { throw 'Git identity must contain no double quote or newline in this PowerShell 5.1 helper.' } }
            # Send commit text through a local file to preserve PS5.1 quotes/newlines.
            $messagePath=Join-Path $paths.Local ('logs\requested_commit_'+[Guid]::NewGuid().ToString('N')+'.txt')
            Write-AtomicBytes $messagePath ((New-Object Text.UTF8Encoding($false)).GetBytes($Message))
            $arguments+=@('-MessageFile',$messagePath)
            if ($AuthorName) { $arguments+=@('-AuthorName',$AuthorName) };if ($AuthorEmail) { $arguments+=@('-AuthorEmail',$AuthorEmail) }
            if ($NonInteractive) { $arguments+='-NonInteractive' }
        }
    }
    elseif ($Action -eq 'CreateEnv') { if ($BasePython) { $arguments+=@('-BasePython',$BasePython) };if ($ResumeEnvironment) { $arguments+='-ResumeEnvironment' } }
    else {
        if ($PythonExe) { $arguments+=@('-PythonExe',$PythonExe) }
        if ($Action -eq 'ImportInputs') { if (-not $SourceInputs) { throw 'Optional ImportInputs requires an explicit -SourceInputs. Inputs already normalized by the installer need no import.' };$arguments+=@('-SourceInputs',$SourceInputs) }
        if ($Action -eq 'Export') {
            if (-not $Destination) { throw '-Destination is required for Export.' }
            $arguments+=@('-Destination',$Destination);if ($IncludePrepared) { $arguments+='-IncludePrepared' }
        }
        if ($Action -in @('Verify','Import')) { if (-not $BundleRoot) { throw '-BundleRoot is required.' };$arguments+=@('-BundleRoot',$BundleRoot) }
    }
    $old=$ErrorActionPreference;$oldConsole=[Console]::OutputEncoding
    try {
        $ErrorActionPreference='Continue';[Console]::OutputEncoding=New-Object Text.UTF8Encoding($false)
        & $child @arguments | Out-Host
        $code=$LASTEXITCODE
    }
    finally { $ErrorActionPreference=$old;[Console]::OutputEncoding=$oldConsole }
    if ($Action -eq 'Status') {
        Write-Host ('EWELD Root: '+$paths.Root)
        Write-Host ('Dedicated environment: '+$paths.Venv)
        Write-Host ('Machine record exists: '+(Test-Path -LiteralPath $paths.LocalConfig -PathType Leaf))
        Write-Host ('Active operation marker exists: '+(Test-Path -LiteralPath (Join-Path $paths.Local 'ACTIVE_OPERATION.json') -PathType Leaf))
    }
    exit ([int]$code)
}
catch { Write-Error $_ -ErrorAction Continue;exit 1 }

finally { if ($null -ne $workspaceWriteLock) { Exit-WorkspaceWriteLock $workspaceWriteLock } }
