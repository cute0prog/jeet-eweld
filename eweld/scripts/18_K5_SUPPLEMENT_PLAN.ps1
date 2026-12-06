[CmdletBinding()]
param(
    [ValidateSet('Plan')]
    [string]$Action = 'Plan',
    [string]$Root = 'D:\jeet_eweld',
    [string]$SourceRun = '',
    [string]$Membership = ''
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
    Write-Host 'K5 PLAN ONLY: this command does not start K5 training or replace K3 results.'
    $result = Invoke-JeetDiagnosticAction -Root $Root -Action 'k5_plan' -LauncherScript $PSCommandPath -SourceRun $SourceRun -Membership $Membership
    exit ([int]$result)
}
catch {
    Write-Error $_ -ErrorAction Continue
    Write-Host 'EWELD K5 plan bootstrap exit code: 1'
    exit 1
}
