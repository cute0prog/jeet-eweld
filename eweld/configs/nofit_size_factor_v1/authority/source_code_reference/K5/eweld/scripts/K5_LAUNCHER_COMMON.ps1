# Shared functions for the independent Spectral K5 launchers. Windows PowerShell 5.1+.
Set-StrictMode -Version Latest

function Assert-K5NoReparse([string]$Path) {
    $current = [IO.Path]::GetFullPath($Path)
    while ($current) {
        if (Test-Path -LiteralPath $current) {
            $item = Get-Item -LiteralPath $current -Force
            if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw ('Reparse point is not accepted for K5 reads/writes: ' + $current)
            }
        }
        $parent = [IO.Path]::GetDirectoryName($current)
        if (-not $parent -or $parent -eq $current) { break }
        $current = $parent
    }
}

function Get-K5Root([string]$Root) {
    if ($Root -notmatch '^[A-Za-z]:[\\/]') { throw 'Root must be an absolute local drive path, for example D:\jeet_eweld.' }
    $value = [IO.Path]::GetFullPath($Root).TrimEnd([IO.Path]::DirectorySeparatorChar)
    Assert-K5NoReparse $value
    if (-not (Test-Path -LiteralPath $value -PathType Container)) { throw ('Existing EWELD workspace not found: ' + $value) }
    return $value
}

function Test-K5PowerShellParser([string[]]$Files) {
    $count = 0
    foreach ($file in $Files) {
        if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw ('PowerShell file is missing: ' + $file) }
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

function Invoke-K5Retry([scriptblock]$Operation) {
    for ($attempt = 0; $attempt -lt 5; $attempt++) {
        try { return (& $Operation) }
        catch {
            $exception = $_.Exception
            while ($null -ne $exception.InnerException) { $exception = $exception.InnerException }
            $native = $exception.HResult -band 65535
            if ($native -notin @(5, 32, 33) -or $attempt -eq 4) { throw }
            Start-Sleep -Milliseconds (200 * ($attempt + 1))
        }
    }
}

function Invoke-K5LoggedNative([string]$Executable, [string[]]$Arguments, [string]$LogPath) {
    $utf8 = New-Object System.Text.UTF8Encoding($false)
    $previousPreference = $ErrorActionPreference
    $previousEncoding = [Console]::OutputEncoding
    Assert-K5NoReparse $LogPath
    $writer = Invoke-K5Retry { New-Object System.IO.StreamWriter($LogPath, $false, $utf8) }
    $startFailure = $false
    $code = $null
    try {
        # PS5 turns native stderr into ErrorRecord objects. Log them as stderr,
        # while checking process-start failures separately from its real exit code.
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
    if ($startFailure) { throw 'PowerShell could not start the owned executable; a stale exit code was not accepted.' }
    if ($null -eq $code) { throw 'No native exit code was captured.' }
    return [int]$code
}

function Write-K5UniqueJson([string]$Path, $Value) {
    $bytes = (New-Object System.Text.UTF8Encoding($false)).GetBytes(($Value | ConvertTo-Json -Depth 30) + "`n")
    Assert-K5NoReparse $Path
    Invoke-K5Retry {
        $stream = $null
        try {
            $stream = New-Object System.IO.FileStream($Path, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::Read)
            $stream.Write($bytes, 0, $bytes.Length)
            $stream.Flush($true)
        }
        finally { if ($null -ne $stream) { $stream.Dispose() } }
    }
}

function Complete-K5Launcher([string]$LogDir, $Report) {
    Assert-K5NoReparse $LogDir
    Invoke-K5Retry { [IO.Directory]::CreateDirectory($LogDir) | Out-Null }
    $summary = Join-Path $LogDir 'LAUNCHER_SUMMARY.json'
    Write-K5UniqueJson $summary $Report
    Write-Host ('Launcher summary: ' + $summary)
    if ([int]$Report.final_exit_code -ne 0) {
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $zip = $LogDir + '.zip'
        Assert-K5NoReparse $zip
        if (Test-Path -LiteralPath $zip) { throw ('Refusing to replace launcher evidence: ' + $zip) }
        # A unique evidence name avoids replacement races with file scanners.
        [IO.Compression.ZipFile]::CreateFromDirectory($LogDir, $zip, [IO.Compression.CompressionLevel]::Optimal, $false)
        $digest = Invoke-K5Retry { (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLowerInvariant() }
        Write-Host ('Launcher evidence ZIP (diagnostics only): ' + $zip)
        Write-Host ('SHA256: ' + $digest)
        Write-Host 'A launcher ZIP records this command. The Python RETURN ZIP records the experiment or partial result.'
    }
}
