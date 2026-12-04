[CmdletBinding()]
param([string]$Root='D:\jeet_eweld',[string]$PythonExe,[Parameter(Mandatory=$true)][string]$BundleRoot)
$ErrorActionPreference='Stop'
try {
    . (Join-Path $PSScriptRoot '..\..\tools\COMMON.ps1')
    $code=Invoke-PortableBackend -Action 'restore-transfer' -Root $Root -PythonExe $PythonExe -ScriptDirectory $PSScriptRoot -BundleRoot $BundleRoot
    exit $code
}
catch { Write-Error $_ -ErrorAction Continue;exit 1 }
