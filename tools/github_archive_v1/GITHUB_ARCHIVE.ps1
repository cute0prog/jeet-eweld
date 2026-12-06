[CmdletBinding()]
param(
    [ValidateSet('Prepare','Publish','Status')][string]$Action = 'Publish',
    [string]$Root = 'D:\jeet_eweld',
    [string]$Python = '',
    [string]$Message = 'Archive EWELD experiment source and audited result summaries'
)
# External helper: do not install over an experiment source or the existing Git helper.
Set-StrictMode -Version Latest
$ErrorActionPreference='Stop'
$exitCode=1
$runId=[DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')+'_'+[Guid]::NewGuid().ToString('N')
$logDir=Join-Path ([IO.Path]::GetTempPath()) ('JEET_EWELD_GITHUB_LAUNCHER\'+$runId)
$changedEnvironment=$false
$savedEnvironment=@{}
$report=[ordered]@{
    schema='JEET_EWELD_GITHUB_ARCHIVE_LAUNCHER_V1';started_utc=[DateTime]::UtcNow.ToString('o')
    action=$Action;root=$Root;expected_repository='cute0prog/jeet-eweld'
    package=$PSScriptRoot;status='STARTING';error=$null;native_parser='NOT_RUN'
    package_manifest_status='NOT_CHECKED';package_manifest_sha256=$null;package_manifest_files=0
    python=$null;python_started=$false;python_exit_code=$null;final_exit_code=1;evidence_error=$null
    upload_status='NOT_DETERMINED_BY_LAUNCHER';credential_values_recorded=$false
    environment_installation=$false;training_started=$false;gpu_process_inspection=$false
}

function Assert-ArchiveNoReparse([string]$Path) {
    $current=[IO.Path]::GetFullPath($Path)
    while ($current) {
        if (Test-Path -LiteralPath $current) {
            $item=Get-Item -LiteralPath $current -Force
            if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw ('A reparse point is not accepted: '+$current)
            }
        }
        $parent=[IO.Path]::GetDirectoryName($current)
        if (-not $parent -or $parent -eq $current) { break }
        $current=$parent
    }
}

function Invoke-ArchiveReadRetry([scriptblock]$Operation) {
    for ($attempt=0;$attempt -lt 5;$attempt++) {
        try { return (& $Operation) }
        catch {
            $inner=$_.Exception
            while ($null -ne $inner.InnerException) { $inner=$inner.InnerException }
            if (($inner.HResult -band 65535) -notin @(5,32,33) -or $attempt -eq 4) { throw }
            Start-Sleep -Milliseconds (200*($attempt+1))
        }
    }
}

function Test-ArchiveNativeParser {
    $files=@(Get-ChildItem -LiteralPath $PSScriptRoot -File -Filter '*.ps1')
    foreach ($file in $files) {
        $tokens=$null;$errors=$null
        [Management.Automation.Language.Parser]::ParseFile($file.FullName,[ref]$tokens,[ref]$errors)|Out-Null
        if (@($errors).Count -ne 0) {
            throw ('PowerShell parser failed: '+$file.Name+' | '+(($errors|ForEach-Object{$_.Message})-join '; '))
        }
    }
    Write-Host ('Native PowerShell parser PASS: '+$files.Count+' GitHub archive scripts.')
}

function Test-ArchivePackage {
    $manifestPath=Join-Path $PSScriptRoot 'PACKAGE_MANIFEST.json'
    Assert-ArchiveNoReparse $manifestPath
    if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) { throw 'PACKAGE_MANIFEST.json is missing. Extract the complete package first.' }
    $manifest=Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8|ConvertFrom-Json
    $entries=@($manifest.files)
    if ($entries.Count -eq 0) { throw 'Package manifest has no files.' }
    $seen=@{}
    foreach ($entry in $entries) {
        $relative=([string]$entry.path).Replace('\','/')
        if (-not $relative -or $relative.StartsWith('/') -or $relative.Contains(':') -or
            $relative.Contains('//') -or $relative -match '(^|/)\.\.?(/|$)' -or $relative -ceq 'PACKAGE_MANIFEST.json') {
            throw ('Unsafe or recursive package path: '+$relative)
        }
        if ($seen.ContainsKey($relative)) { throw ('Duplicate/case-colliding package path: '+$relative) }
        $seen[$relative]=$true
        if ([string]$entry.sha256 -notmatch '^[0-9a-fA-F]{64}$' -or [string]$entry.bytes -notmatch '^\d+$') {
            throw ('Invalid package file identity: '+$relative)
        }
        $path=Join-Path $PSScriptRoot ($relative.Replace('/','\'))
        Assert-ArchiveNoReparse $path
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw ('Missing package file: '+$relative) }
        if ((Get-Item -LiteralPath $path -Force).Length -ne [long]$entry.bytes) { throw ('Package size differs: '+$relative) }
        $digest=Invoke-ArchiveReadRetry { (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() }
        if ($digest -cne ([string]$entry.sha256).ToLowerInvariant()) { throw ('Package SHA256 differs: '+$relative) }
    }
    $report.package_manifest_status='PASS'
    $report.package_manifest_sha256=(Get-FileHash -LiteralPath $manifestPath -Algorithm SHA256).Hash.ToLowerInvariant()
    $report.package_manifest_files=$entries.Count
    Write-Host ('Package manifest PASS: '+$entries.Count+' files.')
}

function Invoke-ArchivePython([string]$Executable,[string[]]$Arguments,[string]$LogPath) {
    $writer=Invoke-ArchiveReadRetry { New-Object IO.StreamWriter($LogPath,$false,(New-Object Text.UTF8Encoding($false))) }
    $previousPreference=$ErrorActionPreference
    $previousEncoding=[Console]::OutputEncoding
    $code=$null;$startFailure=$false
    try {
        $ErrorActionPreference='Continue'
        [Console]::OutputEncoding=New-Object Text.UTF8Encoding($false)
        $global:LASTEXITCODE=$null
        & $Executable @Arguments 2>&1 | ForEach-Object {
            if ($_ -is [Management.Automation.ErrorRecord]) {
                if ($_.FullyQualifiedErrorId -eq 'NativeCommandFailed' -or
                    $_.Exception -is [Management.Automation.ApplicationFailedException] -or
                    $_.Exception -is [Management.Automation.CommandNotFoundException]) { $startFailure=$true }
            }
            $line=$_.ToString()
            $writer.WriteLine($line);$writer.Flush()
            Write-Host $line
        }
        $code=$LASTEXITCODE
    }
    finally {
        $writer.Dispose()
        $ErrorActionPreference=$previousPreference
        [Console]::OutputEncoding=$previousEncoding
    }
    if ($startFailure) { throw 'PowerShell could not start Python. A stale native exit code was not accepted.' }
    if ($null -eq $code) { throw 'Python returned no native exit code.' }
    return [int]$code
}

function Write-ArchiveLauncherEvidence([string]$Directory,$Value) {
    Assert-ArchiveNoReparse $Directory
    [IO.Directory]::CreateDirectory($Directory)|Out-Null
    $path=Join-Path $Directory 'LAUNCHER_SUMMARY.json'
    $bytes=(New-Object Text.UTF8Encoding($false)).GetBytes(($Value|ConvertTo-Json -Depth 40)+"`n")
    $stream=$null
    try {
        $stream=New-Object IO.FileStream($path,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::Read)
        $stream.Write($bytes,0,$bytes.Length);$stream.Flush($true)
    }
    finally { if ($null -ne $stream) { $stream.Dispose() } }
    Write-Host ('Launcher summary: '+$path)
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $archive=$Directory+'.zip'
    if (Test-Path -LiteralPath $archive) { throw ('Existing launcher evidence will not be replaced: '+$archive) }
    [IO.Compression.ZipFile]::CreateFromDirectory($Directory,$archive,[IO.Compression.CompressionLevel]::Optimal,$false)
    Write-Host ('Launcher evidence ZIP: '+$archive)
    Write-Host ('SHA256: '+(Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant())
}

try {
    if ($env:OS -ne 'Windows_NT' -or $PSVersionTable.PSVersion -lt [Version]'5.1') { throw 'Use Windows PowerShell 5.1 or later on the EWELD PC.' }
    if ($Root -notmatch '^[A-Za-z]:[\\/]') { throw 'Root must be an absolute local drive path, for example D:\jeet_eweld.' }
    $resolved=[IO.Path]::GetFullPath($Root).TrimEnd([IO.Path]::DirectorySeparatorChar)
    Assert-ArchiveNoReparse $resolved
    Assert-ArchiveNoReparse $PSScriptRoot
    if (-not (Test-Path -LiteralPath $resolved -PathType Container)) { throw ('Workspace root is missing: '+$resolved) }
    $report.root=$resolved
    $logDir=Join-Path $resolved ('.local\logs\github_archive_launcher_'+$runId)
    Assert-ArchiveNoReparse $logDir
    Invoke-ArchiveReadRetry { [IO.Directory]::CreateDirectory($logDir)|Out-Null }
    Test-ArchiveNativeParser
    $report.native_parser='PASS'
    Test-ArchivePackage
    if (-not $Python) { $Python=Join-Path $resolved 'eweld\.venv_paper310\Scripts\python.exe' }
    $Python=[IO.Path]::GetFullPath($Python)
    Assert-ArchiveNoReparse $Python
    if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw ('Existing Python is missing: '+$Python+'. Supply -Python for an existing Python 3.10 or later; no environment will be installed.') }
    $codeRoot=Join-Path $PSScriptRoot 'payload'
    if (-not (Test-Path -LiteralPath (Join-Path $codeRoot 'jeet_git_archive\cli.py') -PathType Leaf)) { throw 'The package CLI is missing.' }
    $environment=[ordered]@{PYTHONPATH=$codeRoot;PYTHONUTF8='1';PYTHONIOENCODING='utf-8';PYTHONDONTWRITEBYTECODE='1';PYTHONNOUSERSITE='1'}
    foreach ($key in $environment.Keys) { $savedEnvironment[$key]=[Environment]::GetEnvironmentVariable($key,'Process') }
    $changedEnvironment=$true
    foreach ($key in $environment.Keys) { [Environment]::SetEnvironmentVariable($key,[string]$environment[$key],'Process') }
    $arguments=@('-B','-u','-m','jeet_git_archive.cli','--root',$resolved,'--action',$Action,'--expected-repository','cute0prog/jeet-eweld','--message',$Message)
    $report.python=$Python;$report.python_started=$true
    Write-Host ('['+[DateTime]::UtcNow.ToString('o')+'] EWELD GITHUB ARCHIVE | Action='+$Action+' | Root='+$resolved)
    Write-Host 'Target repository: cute0prog/jeet-eweld'
    Write-Host 'If Git Credential Manager opens a browser, sign in there. Do not paste passwords or tokens into the report or chat.'
    Write-Host ('Launcher logs: '+$logDir)
    $exitCode=Invoke-ArchivePython -Executable $Python -Arguments $arguments -LogPath (Join-Path $logDir 'CONSOLE.txt')
    $report.python_exit_code=[int]$exitCode
    if ($exitCode -eq 0) { $report.status='ACTION_RETURNED_ZERO' }
    else { $report.status='ACTION_RETURNED_NONZERO' }
    if ($Action -eq 'Publish') {
        Write-Host 'Actual upload success requires the Python UPLOAD_VERIFIED record and its matching remote commit.'
    }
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
            catch { Write-Warning ('Could not restore process environment variable '+$key);if ($exitCode -eq 0) { $exitCode=1 } }
        }
    }
    $report.finished_utc=[DateTime]::UtcNow.ToString('o');$report.final_exit_code=[int]$exitCode
    try { Write-ArchiveLauncherEvidence $logDir $report }
    catch {
        Write-Warning ('Launcher evidence could not be completed: '+$_.Exception.Message)
        if ($exitCode -eq 0) { $exitCode=1 }
        $report.final_exit_code=[int]$exitCode;$report.evidence_error=$_.Exception.Message
        try {
            $fallback=Join-Path ([IO.Path]::GetTempPath()) ('JEET_EWELD_GITHUB_LAUNCHER\'+$runId+'_fallback')
            Write-ArchiveLauncherEvidence $fallback $report
        }
        catch { Write-Warning ('Temporary fallback evidence also failed: '+$_.Exception.Message) }
    }
    Write-Host ('EWELD GitHub archive launcher exit code: '+[int]$exitCode)
}
exit ([int]$exitCode)
