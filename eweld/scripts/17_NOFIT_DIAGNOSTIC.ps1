[CmdletBinding()]
param(
    [ValidateSet('Inspect','Run','Resume','Collect','Status','SelfTest')]
    [string]$Action = 'Inspect',
    [string]$Root = 'D:\jeet_eweld',
    [string]$SourceRun = '',
    [ValidateRange(1,1024)]
    [int]$ChunkOrigins = 32
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$helper = Join-Path $PSScriptRoot 'DIAGNOSTIC_V1_COMMON.ps1'
try {
    if (-not (Test-Path -LiteralPath $helper -PathType Leaf)) { throw ('Diagnostic helper is missing: ' + $helper) }
    $tokens = $null
    $errors = $null
    [Management.Automation.Language.Parser]::ParseFile($helper, [ref]$tokens, [ref]$errors) | Out-Null
    if (@($errors).Count -ne 0) { throw 'Diagnostic helper has PowerShell parser errors.' }
    . $helper
    $map = @{ Inspect='inspect'; Run='run'; Resume='resume'; Collect='collect'; Status='status'; SelfTest='selftest' }
    $result = Invoke-JeetDiagnosticAction -Root $Root -Action $map[$Action] -LauncherScript $PSCommandPath -SourceRun $SourceRun -ChunkOrigins $ChunkOrigins
    exit ([int]$result)
}
catch {
    Write-Error $_ -ErrorAction Continue
    Write-Host 'EWELD diagnostic bootstrap exit code: 1'
    exit 1
}
