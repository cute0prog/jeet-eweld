# Shared launcher/installer helpers. Windows PowerShell 5.1 or later.
# These functions do not inspect GPU processes or acquire a GPU/project-wide mutex.
Set-StrictMode -Version Latest

function Assert-NoFitNoReparse([string]$Path) {
    $current = [IO.Path]::GetFullPath($Path)
    while ($current) {
        if (Test-Path -LiteralPath $current) {
            $item = Get-Item -LiteralPath $current -Force
            if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw ('A reparse point is not accepted for this file operation: ' + $current)
            }
        }
        $parent = [IO.Path]::GetDirectoryName($current)
        if (-not $parent -or $parent -eq $current) { break }
        $current = $parent
    }
}

function Get-NoFitRoot([string]$Root) {
    if ($Root -notmatch '^[A-Za-z]:[\\/]') {
        throw 'Root must be an absolute local drive path, for example D:\jeet_eweld.'
    }
    $value = [IO.Path]::GetFullPath($Root).TrimEnd([IO.Path]::DirectorySeparatorChar)
    Assert-NoFitNoReparse $value
    if (-not (Test-Path -LiteralPath $value -PathType Container)) {
        throw ('The existing EWELD workspace is missing: ' + $value)
    }
    if (-not (Test-Path -LiteralPath (Join-Path $value 'eweld\code') -PathType Container)) {
        throw ('The selected Root has no eweld\code directory: ' + $value)
    }
    return $value
}

function Test-NoFitPowerShellParser([string[]]$Files) {
    $count = 0
    foreach ($file in $Files) {
        if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
            throw ('PowerShell file is missing: ' + $file)
        }
        $tokens = $null
        $parseErrors = $null
        [Management.Automation.Language.Parser]::ParseFile($file, [ref]$tokens, [ref]$parseErrors) | Out-Null
        if (@($parseErrors).Count -ne 0) {
            throw ('PowerShell parser failed: ' + $file + ' | ' + (($parseErrors | ForEach-Object { $_.Message }) -join '; '))
        }
        $count++
    }
    Write-Host ('Native PowerShell parser PASS: ' + $count + ' no-fit scripts.')
}

function Invoke-NoFitRetry([scriptblock]$Operation) {
    for ($attempt = 0; $attempt -lt 5; $attempt++) {
        try { return (& $Operation) }
        catch {
            $inner = $_.Exception
            while ($null -ne $inner.InnerException) { $inner = $inner.InnerException }
            $native = $inner.HResult -band 65535
            if ($native -notin @(5, 32, 33) -or $attempt -eq 4) { throw }
            Start-Sleep -Milliseconds (200 * ($attempt + 1))
        }
    }
}

function Get-NoFitSha256([string]$Path) {
    Assert-NoFitNoReparse $Path
    return (Invoke-NoFitRetry { (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() })
}

function Write-NoFitUniqueJson([string]$Path, $Value) {
    $bytes = (New-Object System.Text.UTF8Encoding($false)).GetBytes(($Value | ConvertTo-Json -Depth 50) + "`n")
    Assert-NoFitNoReparse $Path
    Invoke-NoFitRetry {
        $stream = $null
        try {
            $stream = New-Object System.IO.FileStream($Path, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::Read)
            $stream.Write($bytes, 0, $bytes.Length)
            $stream.Flush($true)
        }
        finally { if ($null -ne $stream) { $stream.Dispose() } }
    }
}

function Invoke-NoFitLoggedNative([string]$Executable, [string[]]$Arguments, [string]$LogPath) {
    $utf8 = New-Object System.Text.UTF8Encoding($false)
    $previousPreference = $ErrorActionPreference
    $previousEncoding = [Console]::OutputEncoding
    Assert-NoFitNoReparse $LogPath
    $writer = Invoke-NoFitRetry { New-Object System.IO.StreamWriter($LogPath, $false, $utf8) }
    $startFailure = $false
    $code = $null
    try {
        # PS5 wraps native stderr as ErrorRecord. A stderr warning is not a failed fit.
        # Reset the native code, then capture it immediately after this process.
        $ErrorActionPreference = 'Continue'
        [Console]::OutputEncoding = $utf8
        $global:LASTEXITCODE = $null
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
    if ($startFailure) { throw 'PowerShell could not start Python; a stale native exit code was not accepted.' }
    if ($null -eq $code) { throw 'Python returned no native exit code.' }
    return [int]$code
}

function Complete-NoFitLauncher([string]$LogDir, $Report, [switch]$AlwaysArchive) {
    Assert-NoFitNoReparse $LogDir
    Invoke-NoFitRetry { [IO.Directory]::CreateDirectory($LogDir) | Out-Null }
    $summary = Join-Path $LogDir 'LAUNCHER_SUMMARY.json'
    Write-NoFitUniqueJson $summary $Report
    Write-Host ('Launcher summary: ' + $summary)
    if ($AlwaysArchive -or [int]$Report.final_exit_code -ne 0) {
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $zip = $LogDir + '.zip'
        Assert-NoFitNoReparse $zip
        if (Test-Path -LiteralPath $zip) { throw ('Refusing to replace existing launcher evidence: ' + $zip) }
        [IO.Compression.ZipFile]::CreateFromDirectory($LogDir, $zip, [IO.Compression.CompressionLevel]::Optimal, $false)
        Write-Host ('Launcher evidence ZIP (diagnostics only): ' + $zip)
        Write-Host ('SHA256: ' + (Get-NoFitSha256 $zip))
        Write-Host 'The Python result ZIP contains analysis results. A launcher ZIP records only this command.'
    }
}

function Get-NoFitOwnedPayloadPath([string]$RelativePath) {
    $value = $RelativePath.Replace('\', '/')
    if (-not $value -or $value.StartsWith('/') -or $value.Contains(':') -or
        $value -match '(^|/)\.\.?(/|$)' -or $value.Contains('//')) {
        throw ('Unsafe payload path: ' + $RelativePath)
    }
    foreach ($segment in $value.Split('/')) {
        if ($segment -match '[<>:"|?*\x00-\x1f]' -or $segment -match '[. ]$' -or
            $segment -match '^(?i:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)') {
            throw ('Invalid Windows payload path segment: ' + $RelativePath)
        }
    }
    $allowed = $value.StartsWith('eweld/code/jeet_size_nofit_v1/', [StringComparison]::Ordinal) -or
        $value.StartsWith('eweld/configs/nofit_size_factor_v1/', [StringComparison]::Ordinal) -or
        $value.StartsWith('eweld/tests/nofit_size_factor_v1/', [StringComparison]::Ordinal) -or
        $value.StartsWith('eweld/docs/nofit_size_factor_v1/', [StringComparison]::Ordinal) -or
        $value -ceq 'eweld/scripts/SIZE_FACTOR_NOFIT.ps1' -or
        $value -ceq 'eweld/scripts/SIZE_FACTOR_NOFIT_COMMON.ps1'
    if (-not $allowed) { throw ('Payload path is outside the new analysis namespace: ' + $value) }
    return $value
}

function Copy-NoFitNewFile([string]$Source, [string]$Destination, [string]$ExpectedSha) {
    Assert-NoFitNoReparse $Source
    Assert-NoFitNoReparse $Destination
    $parent = [IO.Path]::GetDirectoryName($Destination)
    Invoke-NoFitRetry { [IO.Directory]::CreateDirectory($parent) | Out-Null }
    $temporary = Join-Path $parent ('.nofit_install_' + [Guid]::NewGuid().ToString('N') + '.tmp')
    try {
        Invoke-NoFitRetry { [IO.File]::Copy($Source, $temporary, $false) }
        if ((Get-NoFitSha256 $temporary) -ne $ExpectedSha) {
            throw ('Staged payload hash mismatch: ' + $Destination)
        }
        # File.Move is atomic within this directory and refuses an existing target.
        # Existing source/config/result files are never replaced or moved.
        Invoke-NoFitRetry { [IO.File]::Move($temporary, $Destination) }
        if ((Get-NoFitSha256 $Destination) -ne $ExpectedSha) {
            throw ('Installed file hash mismatch: ' + $Destination)
        }
    }
    finally {
        if (Test-Path -LiteralPath $temporary -PathType Leaf) {
            try { Invoke-NoFitRetry { [IO.File]::Delete($temporary) } }
            catch { Write-Warning ('Owned temporary file remains: ' + $temporary) }
        }
    }
}
