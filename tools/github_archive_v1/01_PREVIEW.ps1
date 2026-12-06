[CmdletBinding()]
param(
    [string]$Root = 'D:\jeet_eweld',
    [string]$Python = '',
    [string]$Message = 'Archive EWELD experiment source and audited result summaries'
)
Set-StrictMode -Version Latest
$ErrorActionPreference='Stop'
$exitCode=1
try {
    $runner=Join-Path $PSScriptRoot 'GITHUB_ARCHIVE.ps1'
    $tokens=$null;$errors=$null
    [Management.Automation.Language.Parser]::ParseFile($runner,[ref]$tokens,[ref]$errors)|Out-Null
    if (@($errors).Count -ne 0) { throw 'GitHub archive runner parser failed.' }
    $arguments=@{Action='Prepare';Root=$Root;Message=$Message}
    if ($Python) { $arguments.Python=$Python }
    $global:LASTEXITCODE=$null
    & $runner @arguments
    $code=$LASTEXITCODE
    if ($null -eq $code) { throw 'The archive runner returned no exit code.' }
    $exitCode=[int]$code
}
catch { Write-Error $_ -ErrorAction Continue; $exitCode=1 }
exit ([int]$exitCode)

