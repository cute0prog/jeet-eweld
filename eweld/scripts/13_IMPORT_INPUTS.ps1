[CmdletBinding()]
param([string]$Root='D:\jeet_eweld',[string]$PythonExe,[Parameter(Mandatory=$true)][string]$SourceInputs)
$ErrorActionPreference='Stop'
try {
    . (Join-Path $PSScriptRoot '..\..\tools\COMMON.ps1')
    $code=Invoke-PortableBackend -Action 'import-inputs' -Root $Root -PythonExe $PythonExe -ScriptDirectory $PSScriptRoot -SourceInputs $SourceInputs
    exit $code
}
catch { Write-Error $_ -ErrorAction Continue;exit 1 }
