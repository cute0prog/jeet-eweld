[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Archive,
    [string]$Root = 'D:\jeet_eweld'
)
# Standalone, add-only restore. This same file is included as RESTORE_TRANSFER.ps1.
# No Python environment, raw input, checkpoint, Git state or GPU process is changed.
Set-StrictMode -Version Latest
$ErrorActionPreference='Stop'
$exitCode=1
$zip=$null
$archiveStream=$null
$lock=$null
$runId=[DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')+'_'+[Guid]::NewGuid().ToString('N')
$logDir=Join-Path ([IO.Path]::GetTempPath()) ('JEET_EWELD_NOFIT_RESTORE\'+$runId)
$report=[ordered]@{
    schema='JEET_EWELD_SIZE1_RESTORE_V1';started_utc=[DateTime]::UtcNow.ToString('o')
    archive=$Archive;root=$Root;status='STARTING';error=$null;final_exit_code=1
    policy='VERIFY_ALL_THEN_ADD_ONLY';manifest_sha256=$null;verified_payload_files=0
    identical_reused=@();added=@();raw_inputs_included=$false;environment_included=$false
    training_or_inference_started=$false;gpu_process_inspection=$false
}

function Assert-RestoreNoReparse([string]$Path) {
    $current=[IO.Path]::GetFullPath($Path)
    while ($current) {
        if (Test-Path -LiteralPath $current) {
            $item=Get-Item -LiteralPath $current -Force
            if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) { throw ('Reparse point rejected: '+$current) }
        }
        $parent=[IO.Path]::GetDirectoryName($current)
        if (-not $parent -or $parent -eq $current) { break }
        $current=$parent
    }
}

function Invoke-RestoreRetry([scriptblock]$Operation) {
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

function Get-RestoreStreamSha([IO.Stream]$Stream) {
    $algorithm=[Security.Cryptography.SHA256]::Create()
    try {
        $digest=$algorithm.ComputeHash($Stream)
        return ([BitConverter]::ToString($digest)).Replace('-','').ToLowerInvariant()
    }
    finally { $algorithm.Dispose() }
}

function Get-RestoreFileSha([string]$Path) {
    Assert-RestoreNoReparse $Path
    $stream=Invoke-RestoreRetry { [IO.File]::Open($Path,[IO.FileMode]::Open,[IO.FileAccess]::Read,[IO.FileShare]::Read) }
    try { return (Get-RestoreStreamSha $stream) }
    finally { $stream.Dispose() }
}

function Get-RestoreAllowedPath([string]$Relative) {
    $value=$Relative.Replace('\','/')
    if (-not $value -or $value.StartsWith('/') -or $value.Contains(':') -or
        $value.Contains('//') -or $value -match '(^|/)\.\.?(/|$)') { throw ('Unsafe transfer path: '+$Relative) }
    foreach ($segment in $value.Split('/')) {
        if ($segment -match '[<>:"|?*\x00-\x1f]' -or $segment -match '[. ]$' -or
            $segment -match '^(?i:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)') {
            throw ('Invalid Windows transfer path: '+$Relative)
        }
    }
    if ($value -match '(?i)\.(?:pt|pth|ckpt)$') { throw ('Checkpoint payload is outside this transfer scope: '+$value) }
    if ($value -match '(?i)\.lock$') { throw ('Active lock payload is outside this transfer scope: '+$value) }
    $ownedCode=$value.StartsWith('eweld/code/jeet_size_nofit_v1/',[StringComparison]::Ordinal)
    $referenceCode=$value.StartsWith('eweld/code/jeet_forecast_v1/',[StringComparison]::Ordinal) -or
        $value.StartsWith('eweld/code/jeet_forecast_k5_v1/',[StringComparison]::Ordinal) -or
        $value.StartsWith('eweld/code/jeet_portable/',[StringComparison]::Ordinal)
    $code=($ownedCode -or $referenceCode) -and $value.EndsWith('.py',[StringComparison]::OrdinalIgnoreCase)
    $referenceSourceJsonPaths=@(
        'eweld/code/jeet_forecast_v1/vendor/jeet_original/config/stage07_adaptive_global.json',
        'eweld/code/jeet_forecast_v1/vendor/jeet_original/config/stage08_adaptation_shrinkage.json',
        'eweld/code/jeet_forecast_k5_v1/vendor/jeet_original/config/stage07_adaptive_global.json',
        'eweld/code/jeet_forecast_k5_v1/vendor/jeet_original/config/stage08_adaptation_shrinkage.json'
    )
    $referenceSourceJson=$referenceSourceJsonPaths -ccontains $value
    $configuration=$value.StartsWith('eweld/configs/nofit_size_factor_v1/',[StringComparison]::Ordinal)
    $referenceConfiguration=$value -cmatch '^eweld/configs/(?:forecast_k3_8model_v1|forecast_spectral_k5_v1)/(?:ORIGINAL_SOURCE_MANIFEST\.json|authority/[^/]+\.json)$'
    $documentation=$value.StartsWith('eweld/docs/nofit_size_factor_v1/',[StringComparison]::Ordinal)
    $script=$value -ceq 'eweld/scripts/SIZE_FACTOR_NOFIT.ps1' -or $value -ceq 'eweld/scripts/SIZE_FACTOR_NOFIT_COMMON.ps1'
    $analysis=$value.StartsWith('eweld/results/nofit_size_factor_v1/',[StringComparison]::Ordinal)
    if ($analysis -and ($value -match '(?i)/(?:returns|transfers)/' -or $value -match '(?i)\.lock$')) {
        throw ('Recursive export or active lock is excluded from transfer: '+$value)
    }
    $k3=$value.StartsWith('eweld/results/forecast_k3_8model_v1/runs/main_v1_826ed2c65a037a1f92bd7021/',[StringComparison]::Ordinal)
    $k5=$value.StartsWith('eweld/results/forecast_spectral_k5_v1/runs/main_v1_0afc08a3ce69144de1669435/',[StringComparison]::Ordinal)
    if (-not ($code -or $referenceSourceJson -or $configuration -or $referenceConfiguration -or $documentation -or $script -or $analysis -or $k3 -or $k5)) {
        throw ('Transfer path is outside the declared no-fit dependency scope: '+$value)
    }
    return $value
}

function Read-RestoreEntryText($Entry) {
    $inputStream=$Entry.Open()
    $reader=New-Object IO.StreamReader($inputStream,(New-Object Text.UTF8Encoding($false,$true)),$true)
    try { return $reader.ReadToEnd() }
    finally { $reader.Dispose(); $inputStream.Dispose() }
}

function Test-RestoreScriptText([string]$Text,[string]$Name) {
    $tokens=$null;$errors=$null
    [Management.Automation.Language.Parser]::ParseInput($Text,[ref]$tokens,[ref]$errors)|Out-Null
    if (@($errors).Count -ne 0) { throw ('PowerShell parser failed for '+$Name+' | '+(($errors|ForEach-Object{$_.Message})-join '; ')) }
}

try {
    if ($env:OS -ne 'Windows_NT' -or $PSVersionTable.PSVersion.Major -lt 5) { throw 'Use Windows PowerShell 5.1 or later.' }
    if ($Root -notmatch '^[A-Za-z]:[\\/]') { throw 'Root must be an absolute local drive path.' }
    $resolved=[IO.Path]::GetFullPath($Root).TrimEnd([IO.Path]::DirectorySeparatorChar)
    $archivePath=[IO.Path]::GetFullPath($Archive)
    Assert-RestoreNoReparse $resolved
    Assert-RestoreNoReparse $archivePath
    if (-not (Test-Path -LiteralPath $archivePath -PathType Leaf)) { throw ('Transfer archive is missing: '+$archivePath) }
    $report.root=$resolved;$report.archive=$archivePath
    [IO.Directory]::CreateDirectory($logDir)|Out-Null
    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $archiveStream=Invoke-RestoreRetry { [IO.File]::Open($archivePath,[IO.FileMode]::Open,[IO.FileAccess]::Read,[IO.FileShare]::Read) }
    $zip=New-Object IO.Compression.ZipArchive($archiveStream,[IO.Compression.ZipArchiveMode]::Read,$false)
    $entryIndex=@{}
    foreach ($entry in $zip.Entries) {
        if ($entry.FullName.EndsWith('/')) { continue }
        if ($entryIndex.ContainsKey($entry.FullName)) { throw ('Duplicate/case-colliding ZIP entry: '+$entry.FullName) }
        $entryIndex[$entry.FullName]=$entry
    }
    if (-not $entryIndex.ContainsKey('TRANSFER_MANIFEST.json')) { throw 'TRANSFER_MANIFEST.json is absent.' }
    if (-not $entryIndex.ContainsKey('RESTORE_TRANSFER.ps1')) { throw 'RESTORE_TRANSFER.ps1 is absent.' }
    $manifestEntry=$entryIndex['TRANSFER_MANIFEST.json']
    $manifestText=Read-RestoreEntryText $manifestEntry
    $manifest=$manifestText|ConvertFrom-Json
    if ($manifest.schema -cne 'JEET_EWELD_SIZE1_TRANSFER_V1' -or $manifest.analysis_only -ne $true) {
        throw 'The ZIP is not the declared size-factor no-fit transfer schema.'
    }
    $manifestStream=$manifestEntry.Open()
    try { $report.manifest_sha256=Get-RestoreStreamSha $manifestStream }
    finally { $manifestStream.Dispose() }
    Test-RestoreScriptText (Read-RestoreEntryText $entryIndex['RESTORE_TRANSFER.ps1']) 'RESTORE_TRANSFER.ps1'

    $expectedEntries=@{'TRANSFER_MANIFEST.json'=$true;'RESTORE_TRANSFER.ps1'=$true}
    if ($entryIndex.ContainsKey('README_TRANSFER_KO.txt')) { $expectedEntries['README_TRANSFER_KO.txt']=$true }
    $seen=@{}
    $planned=New-Object System.Collections.Generic.List[object]
    $records=@($manifest.files)
    if ($records.Count -eq 0) { throw 'Transfer manifest has no payload files.' }
    foreach ($record in $records) {
        $relative=Get-RestoreAllowedPath ([string]$record.path)
        if ($seen.ContainsKey($relative)) { throw ('Duplicate/case-colliding manifest path: '+$relative) }
        $seen[$relative]=$true
        $entryName='payload/'+$relative
        $expectedEntries[$entryName]=$true
        if (-not $entryIndex.ContainsKey($entryName)) { throw ('Payload entry is missing: '+$entryName) }
        $entry=$entryIndex[$entryName]
        if ([string]$record.sha256 -notmatch '^[0-9a-fA-F]{64}$' -or [string]$record.bytes -notmatch '^\d+$') {
            throw ('Invalid file identity in transfer manifest: '+$relative)
        }
        if ($entry.Length -ne [long]$record.bytes) { throw ('Transfer size mismatch: '+$relative) }
        $destination=Join-Path $resolved ($relative.Replace('/','\'))
        Assert-RestoreNoReparse $destination
        $inputStream=$entry.Open()
        try { $digest=Get-RestoreStreamSha $inputStream }
        finally { $inputStream.Dispose() }
        if ($digest -ne ([string]$record.sha256).ToLowerInvariant()) { throw ('Transfer SHA256 mismatch: '+$relative) }
        if ($relative.EndsWith('.ps1',[StringComparison]::OrdinalIgnoreCase)) {
            Test-RestoreScriptText (Read-RestoreEntryText $entry) $relative
        }
        $reused=$false
        if (Test-Path -LiteralPath $destination) {
            if (-not (Test-Path -LiteralPath $destination -PathType Leaf)) { throw ('A directory occupies the transfer destination file: '+$destination) }
            if ((Get-Item -LiteralPath $destination -Force).Length -ne $entry.Length -or
                (Get-RestoreFileSha $destination) -ne $digest) {
                throw ('Existing destination differs; no restore copy has begun: '+$destination)
            }
            $reused=$true
        }
        $planned.Add([pscustomobject]@{relative=$relative;entry=$entry;destination=$destination;sha256=$digest;reused=$reused})
        $report.verified_payload_files++
        if (($report.verified_payload_files % 100) -eq 0) {
            Write-Host ('Verified transfer payloads '+$report.verified_payload_files+'/'+$records.Count)
        }
    }
    foreach ($name in $entryIndex.Keys) {
        if (-not $expectedEntries.ContainsKey($name)) { throw ('Unexpected ZIP file outside manifest: '+$name) }
    }
    if ($entryIndex.Count -ne $expectedEntries.Count) { throw 'Transfer ZIP and manifest entry sets differ.' }
    Write-Host ('Transfer preflight PASS: '+$report.verified_payload_files+' payload files; native PowerShell parser PASS.')

    # No payload copy is performed until every incoming and existing file is verified.
    # Use the same open file as Python's one-byte writer lock. FileShare.None
    # prevents a new Python open, and rejects an already-open Python writer.
    $lockPath=Join-Path $resolved 'eweld\results\nofit_size_factor_v1\.writer.lock'
    Assert-RestoreNoReparse $lockPath
    Invoke-RestoreRetry { [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($lockPath))|Out-Null }
    try { $lock=New-Object IO.FileStream($lockPath,[IO.FileMode]::OpenOrCreate,[IO.FileAccess]::ReadWrite,[IO.FileShare]::None) }
    catch { throw ('Another no-fit writer holds the lock, or the path is inaccessible: '+$lockPath+' | '+$_.Exception.Message) }
    foreach ($item in $planned) {
        # Recheck ALL destinations after locking, before the first payload copy.
        if (Test-Path -LiteralPath $item.destination) {
            if (-not (Test-Path -LiteralPath $item.destination -PathType Leaf) -or
                (Get-RestoreFileSha $item.destination) -ne $item.sha256) {
                throw ('Destination changed after preflight; it will not be overwritten: '+$item.destination)
            }
            $item.reused=$true
        }
        else { $item.reused=$false }
    }
    foreach ($item in $planned) {
        if ($item.reused) {
            $report.identical_reused+=@($item.relative)
            continue
        }
        $parent=[IO.Path]::GetDirectoryName($item.destination)
        Assert-RestoreNoReparse $parent
        Invoke-RestoreRetry { [IO.Directory]::CreateDirectory($parent)|Out-Null }
        $temporary=Join-Path $parent ('.nofit_restore_'+[Guid]::NewGuid().ToString('N')+'.tmp')
        try {
            $inputStream=$null;$outputStream=$null
            try {
                $inputStream=$item.entry.Open()
                $outputStream=Invoke-RestoreRetry { New-Object IO.FileStream($temporary,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::Read) }
                $inputStream.CopyTo($outputStream,1048576)
                $outputStream.Flush($true)
            }
            finally {
                if ($null -ne $outputStream) { $outputStream.Dispose() }
                if ($null -ne $inputStream) { $inputStream.Dispose() }
            }
            if ((Get-RestoreFileSha $temporary) -ne $item.sha256) { throw ('Staged restore SHA256 mismatch: '+$item.relative) }
            Invoke-RestoreRetry { [IO.File]::Move($temporary,$item.destination) }
            $report.added+=@($item.relative)
        }
        finally {
            if (Test-Path -LiteralPath $temporary -PathType Leaf) {
                try { Invoke-RestoreRetry { [IO.File]::Delete($temporary) } }
                catch { Write-Warning ('Owned restore temporary file remains: '+$temporary) }
            }
        }
    }
    $report.status='RESTORED_VERIFIED_ADD_ONLY';$exitCode=0
    Write-Host ('Restore complete: added='+$report.added.Count+'; identical reused='+$report.identical_reused.Count)
    Write-Host 'No Python environment, raw input, checkpoint or Git state was restored. Use an existing compatible environment.'
    Write-Host ('Next: & '+(Join-Path $resolved 'eweld\scripts\SIZE_FACTOR_NOFIT.ps1')+' -Action Check -Root '+$resolved)
    Write-Host 'Check is required before Resume; this restore did not run any analysis or model.'
}
catch {
    $report.status='FAILED';$report.error=$_.Exception.Message
    Write-Error $_ -ErrorAction Continue
    Write-Warning 'No existing destination file was replaced. Preserve this evidence and rerun the same archive after resolving the reported issue.'
}
finally {
    if ($null -ne $lock) { $lock.Dispose() }
    if ($null -ne $zip) { $zip.Dispose() }
    if ($null -ne $archiveStream) { $archiveStream.Dispose() }
    $report.finished_utc=[DateTime]::UtcNow.ToString('o');$report.final_exit_code=$exitCode
    try {
        [IO.Directory]::CreateDirectory($logDir)|Out-Null
        $summary=Join-Path $logDir 'RESTORE_SUMMARY.json'
        $bytes=(New-Object Text.UTF8Encoding($false)).GetBytes(($report|ConvertTo-Json -Depth 30)+"`n")
        $stream=New-Object IO.FileStream($summary,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::Read)
        try { $stream.Write($bytes,0,$bytes.Length);$stream.Flush($true) }
        finally { $stream.Dispose() }
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $evidenceZip=$logDir+'.zip'
        [IO.Compression.ZipFile]::CreateFromDirectory($logDir,$evidenceZip,[IO.Compression.CompressionLevel]::Optimal,$false)
        Write-Host ('Restore evidence ZIP: '+$evidenceZip)
        Write-Host ('SHA256: '+(Get-RestoreFileSha $evidenceZip))
    }
    catch {
        Write-Warning ('Restore evidence could not be completed: '+$_.Exception.Message)
        Write-Host ('Preserved restore log directory: '+$logDir)
        if ($exitCode -eq 0) { $exitCode=1 }
    }
    Write-Host ('EWELD no-fit restore exit code: '+$exitCode)
}
exit $exitCode
