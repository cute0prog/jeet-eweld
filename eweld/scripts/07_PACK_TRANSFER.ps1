[CmdletBinding()]
param([string]$Root='D:\jeet_eweld',[string]$PythonExe,[Parameter(Mandatory=$true)][string]$Destination,[switch]$IncludePrepared)
$ErrorActionPreference='Stop'
try {
    . (Join-Path $PSScriptRoot '..\..\tools\COMMON.ps1')
    $code=Invoke-PortableBackend -Action 'pack-transfer' -Root $Root -PythonExe $PythonExe -ScriptDirectory $PSScriptRoot -Destination $Destination -IncludePrepared:$IncludePrepared
    exit $code
}
catch { Write-Error $_ -ErrorAction Continue;exit 1 }
