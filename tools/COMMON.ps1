# PowerShell 5.1. Dot-source this helper; it does not run an experiment.
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$script:ExpectedRemote = 'https://github.com/cute0prog/jeet-eweld.git'

function Get-FullLocalPath([string]$Path,[string]$Name) {
    if ([string]::IsNullOrWhiteSpace($Path)) { throw ($Name + ' is empty.') }
    if (-not [System.IO.Path]::IsPathRooted($Path)) { throw ($Name + ' must be an absolute path: ' + $Path) }
    $full = [System.IO.Path]::GetFullPath($Path).TrimEnd('\')
    if ($full.Length -le 3) { throw ($Name + ' cannot be a drive root.') }
    return $full
}
function Assert-NoReparse([string]$Path) {
    $current = [System.IO.Path]::GetFullPath($Path)
    while ($current) {
        if (Test-Path -LiteralPath $current) {
            $item = Get-Item -LiteralPath $current -Force
            if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw ('Reparse point/junction is not accepted for controlled writes: ' + $current)
            }
        }
        $parent = [System.IO.Path]::GetDirectoryName($current)
        if (-not $parent -or $parent -eq $current) { break }
        $current = $parent
    }
}
function Get-PortablePaths([string]$Root) {
    $r=Get-FullLocalPath $Root 'Root'
    $parts=$r -split '[\\/]'
    if (@($parts | Where-Object { $_ -in @('vea','jeet_vea') }).Count) { throw 'An EWELD command cannot use a VEA workspace path.' }
    [pscustomobject]@{Root=$r;Repo=$r;Dataset=(Join-Path $r 'eweld');Tools=(Join-Path $r 'tools');
        Inputs=(Join-Path $r 'eweld\inputs');Cache=(Join-Path $r 'eweld\cache');Results=(Join-Path $r 'eweld\results');
        Local=(Join-Path $r '.local');LocalConfig=(Join-Path $r '.local\machine.json');
        Environment=(Join-Path $r 'eweld\environment');Venv=(Join-Path $r 'eweld\.venv_paper310');
        Python=(Join-Path $r 'eweld\.venv_paper310\Scripts\python.exe')}
}
function Invoke-IoRetry([scriptblock]$Operation) {
    $delays = @(50,100,200,400,800,1200)
    for ($attempt=0; $attempt -lt 7; $attempt++) {
        try { return (& $Operation) }
        catch {
            $base = $_.Exception.GetBaseException()
            $code = ([int64]$base.HResult -band 65535)
            if ($base -is [System.ComponentModel.Win32Exception]) { $code = $base.NativeErrorCode }
            if (($code -notin @(5,32,33)) -or $attempt -ge 6) { throw }
            Start-Sleep -Milliseconds $delays[$attempt]
        }
    }
}
function Get-BytesSha256([byte[]]$Bytes) {
    $hasher=[System.Security.Cryptography.SHA256]::Create()
    try { return ([System.BitConverter]::ToString($hasher.ComputeHash($Bytes))).Replace('-','').ToLowerInvariant() }
    finally { $hasher.Dispose() }
}
function Write-AtomicBytes([string]$Path,[byte[]]$Bytes,[switch]$NoClobber) {
    Assert-NoReparse $Path
    $directory=[System.IO.Path]::GetDirectoryName($Path)
    [System.IO.Directory]::CreateDirectory($directory) | Out-Null
    if (-not ('JeetEweldSeparate.NativeMoveV2' -as [type])) {
        Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
namespace JeetEweldSeparate {
 public static class NativeMoveV2 {
  [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
  [return: MarshalAs(UnmanagedType.Bool)]
  public static extern bool MoveFileExW(string existing, string destination, uint flags);
 }
}
'@
    }
    $moveFlags=9
    if ($NoClobber) { $moveFlags=8 }
    $temp=$Path+'.tmp.'+[Guid]::NewGuid().ToString('N')
    try {
        Invoke-IoRetry { [System.IO.File]::WriteAllBytes($temp,$Bytes) } | Out-Null
        Invoke-IoRetry {
            if (-not [JeetEweldSeparate.NativeMoveV2]::MoveFileExW($temp,$Path,$moveFlags)) {
                throw (New-Object System.ComponentModel.Win32Exception([Runtime.InteropServices.Marshal]::GetLastWin32Error()))
            }
        } | Out-Null
        # A completed commit is not repeated when the readback is briefly locked.
        $actual=[byte[]]@(Invoke-IoRetry { [System.IO.File]::ReadAllBytes($Path) })
        if ([Convert]::ToBase64String($actual) -ne [Convert]::ToBase64String($Bytes)) {
            throw ('Committed bytes differ: '+$Path)
        }
    }
    finally { if (Test-Path -LiteralPath $temp) { try { Invoke-IoRetry { Remove-Item -LiteralPath $temp -Force } | Out-Null } catch { Write-Warning ('Temporary file retained: '+$temp) } } }
}
function Write-AtomicJson([string]$Path,$Value) {
    $utf8=New-Object System.Text.UTF8Encoding($false)
    Write-AtomicBytes $Path ($utf8.GetBytes(($Value | ConvertTo-Json -Depth 30)+"`n"))
}
function Invoke-Capture([string]$Executable,[string[]]$Arguments) {
    $old=$ErrorActionPreference
    $oldConsoleEncoding=[Console]::OutputEncoding
    try {
        $ErrorActionPreference='Continue'
        [Console]::OutputEncoding=New-Object Text.UTF8Encoding($false)
        $lines=@(& $Executable @Arguments 2>&1)
        $code=$LASTEXITCODE
    }
    finally { $ErrorActionPreference=$old;[Console]::OutputEncoding=$oldConsoleEncoding }
    [pscustomobject]@{ ExitCode=[int]$code; Text=(($lines | ForEach-Object { $_.ToString() }) -join "`n") }
}
function Invoke-LoggedExternal([string]$Executable,[string[]]$Arguments,[string]$LogPath) {
    $old=$ErrorActionPreference
    $oldConsoleEncoding=[Console]::OutputEncoding
    $utf8=New-Object Text.UTF8Encoding($false)
    $writer=New-Object System.IO.StreamWriter($LogPath,$false,$utf8)
    try {
        $ErrorActionPreference='Continue'
        [Console]::OutputEncoding=$utf8
        & $Executable @Arguments 2>&1 | ForEach-Object {
            $line=$_.ToString()
            $writer.WriteLine($line);$writer.Flush()
            Write-Host $line
        }
        $code=$LASTEXITCODE
    }
    finally { $writer.Dispose();$ErrorActionPreference=$old;[Console]::OutputEncoding=$oldConsoleEncoding }
    return [int]$code
}
function Get-GitExe {
    foreach ($name in @('GIT_DIR','GIT_WORK_TREE','GIT_COMMON_DIR','GIT_INDEX_FILE','GIT_OBJECT_DIRECTORY','GIT_ALTERNATE_OBJECT_DIRECTORIES')) {
        if ([Environment]::GetEnvironmentVariable($name)) { throw ('Clear the process-local '+$name+' variable before using the workspace helper; its value was not changed or displayed.') }
    }
    $command=Get-Command git.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $command) { $command=Get-Command git -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1 }
    if (-not $command) { throw 'Git executable was not found. Open a new PowerShell after Git installation.' }
    return $command.Source
}
function Invoke-GitChecked([string]$Repo,[string[]]$Arguments) {
    $all=@('-c','core.quotepath=false','-C',$Repo)+$Arguments
    $r=Invoke-Capture (Get-GitExe) $all
    if ($r.Text) { Write-Host $r.Text }
    if ($r.ExitCode -ne 0) { throw ('Git failed, exit='+$r.ExitCode+'. No reset/clean/force operation was performed.') }
    return $r
}
function Get-NormalRemote([string]$Url) {
    $s=$Url.Trim().TrimEnd('/').ToLowerInvariant()
    if ($s.StartsWith('git@github.com:')) { $s='https://github.com/'+$s.Substring(15) }
    if ($s.EndsWith('.git')) { $s=$s.Substring(0,$s.Length-4) }
    return $s
}
function Assert-ExpectedRepository([string]$Repo,[switch]$AllowMissingExpectedRemote) {
    foreach ($name in @('GIT_DIR','GIT_WORK_TREE','GIT_COMMON_DIR','GIT_INDEX_FILE','GIT_OBJECT_DIRECTORY','GIT_ALTERNATE_OBJECT_DIRECTORIES')) {
        if ([Environment]::GetEnvironmentVariable($name)) { throw ('Clear the process-local '+$name+' variable before using the workspace helper; its value was not changed or displayed.') }
    }
    Assert-NoReparse $Repo
    $gitDir=Join-Path $Repo '.git'
    if (-not (Test-Path -LiteralPath $gitDir -PathType Container)) { throw ('A standard Git checkout is required: '+$Repo) }
    Assert-NoReparse $gitDir
    $top=Invoke-Capture (Get-GitExe) @('-C',$Repo,'rev-parse','--show-toplevel')
    if ($top.ExitCode -ne 0 -or -not ([IO.Path]::GetFullPath($top.Text.Trim()).TrimEnd('\').Equals([IO.Path]::GetFullPath($Repo).TrimEnd('\'),[StringComparison]::OrdinalIgnoreCase))) { throw 'Git working-tree root differs from the selected EWELD workspace.' }
    $r=Invoke-Capture (Get-GitExe) @('-C',$Repo,'remote','get-url','origin')
    if ($r.ExitCode -ne 0 -or (Get-NormalRemote $r.Text) -ne (Get-NormalRemote $script:ExpectedRemote)) {
        throw 'The existing origin is not cute0prog/jeet-eweld. Existing files were preserved.'
    }
    $bound=Invoke-Capture (Get-GitExe) @('-C',$Repo,'config','--local','--get','jeet.expectedRemote')
    if ($bound.ExitCode -eq 0) {
        if ((Get-NormalRemote $bound.Text) -ne (Get-NormalRemote $script:ExpectedRemote)) { throw 'jeet.expectedRemote differs from the EWELD repository.' }
    }
    elseif (-not $AllowMissingExpectedRemote) { throw 'Local jeet.expectedRemote is missing. Run tools\JEET.ps1 -Action GitSetup once in this clone.' }
    $worktree=Invoke-Capture (Get-GitExe) @('-C',$Repo,'config','--local','--get','core.worktree')
    if ($worktree.ExitCode -eq 0 -and $worktree.Text.Trim()) { throw 'An external core.worktree binding is not accepted by this independent workspace tool.' }
}
function Initialize-ExpectedRepository([string]$Repo) {
    Assert-ExpectedRepository $Repo -AllowMissingExpectedRemote
    $bound=Invoke-Capture (Get-GitExe) @('-C',$Repo,'config','--local','--get','jeet.expectedRemote')
    if ($bound.ExitCode -ne 0) { Invoke-GitChecked $Repo @('config','--local','jeet.expectedRemote',$script:ExpectedRemote) | Out-Null }
    Assert-ExpectedRepository $Repo
}
function Assert-InstalledRoot([string]$Root,[string]$ScriptDirectory) {
    $paths=Get-PortablePaths $Root
    $actual=[IO.Path]::GetFullPath((Join-Path $ScriptDirectory '..\..')).TrimEnd('\')
    if (-not $actual.Equals($paths.Root,[StringComparison]::OrdinalIgnoreCase)) { throw 'Run scripts installed under <Root>\eweld\scripts with the matching -Root.' }
    Assert-ExpectedRepository $paths.Root
    return $paths
}
function Get-PortablePython([string]$Root,[string]$PythonExe) {
    $paths=Get-PortablePaths $Root
    $selected=$paths.Python
    if ($PythonExe) { $selected=Get-FullLocalPath $PythonExe 'PythonExe' }
    elseif (Test-Path -LiteralPath $paths.LocalConfig -PathType Leaf) {
        $machine=Get-Content -LiteralPath $paths.LocalConfig -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($machine.PSObject.Properties.Name -contains 'python_exe' -and $machine.python_exe) { $selected=Get-FullLocalPath ([string]$machine.python_exe) 'Saved PythonExe' }
    }
    if (-not $selected.Equals($paths.Python,[StringComparison]::OrdinalIgnoreCase)) {
        throw 'EWELD uses only <Root>\eweld\.venv_paper310\Scripts\python.exe. External/VEA Python was not used or modified.'
    }
    Assert-NoReparse $selected
    if (-not (Test-Path -LiteralPath $selected -PathType Leaf)) { throw 'The dedicated EWELD environment is absent. Run tools\JEET.ps1 -Action CreateEnv first.' }
    $probe=Join-Path $paths.Tools 'ENVIRONMENT_PROBE.py'
    $r=Invoke-Capture $selected @('-I','-B',$probe,'--owned-root',$paths.Venv)
    if ($r.ExitCode -ne 0) { if ($r.Text) { Write-Host $r.Text };throw 'Python executable exists but does not belong to the dedicated EWELD virtual environment.' }
    return $selected
}
function Invoke-PortableBackend {
    param([string]$Action,[string]$Root,[string]$PythonExe,[string]$ScriptDirectory,
          [string]$BundleRoot,[string]$Destination,[string]$SourceInputs,[switch]$IncludePrepared)
    $paths=Assert-InstalledRoot $Root $ScriptDirectory
    $cli=Join-Path $paths.Root 'eweld\code\jeet_portable\cli.py'
    if (-not (Test-Path -LiteralPath $cli -PathType Leaf)) { throw ('EWELD CLI is absent: '+$cli) }
    $python=Get-PortablePython $paths.Root $PythonExe
    $arguments=@('-B','-u',$cli,'--action',$Action,'--root',$paths.Root)
    if ($BundleRoot) { $arguments+=@('--bundle-root',(Get-FullLocalPath $BundleRoot 'BundleRoot')) }
    if ($Destination) { $arguments+=@('--destination',(Get-FullLocalPath $Destination 'Destination')) }
    if ($SourceInputs) { $arguments+=@('--source-inputs',(Get-FullLocalPath $SourceInputs 'SourceInputs')) }
    if ($IncludePrepared) { $arguments+='--include-prepared' }
    $old=$ErrorActionPreference;$oldConsoleEncoding=[Console]::OutputEncoding
    $oldUtf8=$env:PYTHONUTF8;$oldEncoding=$env:PYTHONIOENCODING;$oldBytecode=$env:PYTHONDONTWRITEBYTECODE
    try {
        $env:PYTHONUTF8='1';$env:PYTHONIOENCODING='utf-8';$env:PYTHONDONTWRITEBYTECODE='1'
        $ErrorActionPreference='Continue';[Console]::OutputEncoding=New-Object Text.UTF8Encoding($false)
        & $python @arguments | Out-Host
        $code=$LASTEXITCODE
    }
    finally {
        $ErrorActionPreference=$old;[Console]::OutputEncoding=$oldConsoleEncoding
        $env:PYTHONUTF8=$oldUtf8;$env:PYTHONIOENCODING=$oldEncoding;$env:PYTHONDONTWRITEBYTECODE=$oldBytecode
    }
    return [int]$code
}
function Get-FileInventory([string]$Directory,[string[]]$ExcludeTopFolders=@()) {
    Assert-NoReparse $Directory
    $root=[IO.Path]::GetFullPath($Directory).TrimEnd('\')+'\'
    $queue=New-Object System.Collections.Generic.Queue[string]
    $queue.Enqueue($Directory)
    $files=New-Object System.Collections.Generic.List[object]
    while ($queue.Count -gt 0) {
        $current=$queue.Dequeue()
        foreach ($item in @(Get-ChildItem -LiteralPath $current -Force)) {
            if ($current -eq $Directory -and $item.Name -in $ExcludeTopFolders) { continue }
            if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) { throw ('Reparse point in input/clone tree: '+$item.FullName) }
            if ($item.PSIsContainer) { $queue.Enqueue($item.FullName) }
            else { $files.Add([pscustomobject]@{path=$item.FullName.Substring($root.Length).Replace('\','/');bytes=[int64]$item.Length}) }
        }
    }
    return @($files.ToArray() | Sort-Object path)
}

function Enter-WorkspaceWriteLock([string]$Root,[string]$Action) {
    $paths=Get-PortablePaths $Root
    $path=Join-Path $paths.Local 'WORK.lock'
    $marker=Join-Path $paths.Local 'ACTIVE_OPERATION.json'
    Assert-NoReparse $path;Assert-NoReparse $marker
    [IO.Directory]::CreateDirectory($paths.Local) | Out-Null
    $stream=$null;$acquired=$false
    $owner=[Guid]::NewGuid().ToString('N')
    try {
        $stream=[IO.File]::Open($path,[IO.FileMode]::OpenOrCreate,[IO.FileAccess]::ReadWrite,[IO.FileShare]::ReadWrite)
        if ($stream.Length -eq 0) { $stream.WriteByte(48);$stream.Flush() }
        try { $stream.Lock(0,1);$acquired=$true }
        catch { throw 'Another EWELD operation holds WORK.lock. Wait for that operation to finish; no source/environment change was started.' }
        # A leftover marker alone is not a live lock. The OS byte lock is authoritative.
        Write-AtomicJson $marker ([ordered]@{dataset='EWELD';tool='JEET_EWELD_SEPARATE_WORKSPACE_V2_PS';action=$Action;pid=$PID;owner=$owner;started_utc=[DateTime]::UtcNow.ToString('o')})
        return [pscustomobject]@{Stream=$stream;Owner=$owner;Marker=$marker;Root=$paths.Root}
    }
    catch {
        if ($acquired) { try { $stream.Unlock(0,1) } catch {} }
        if ($null -ne $stream) { $stream.Dispose() }
        throw
    }
}
function Exit-WorkspaceWriteLock($Handle) {
    if ($null -eq $Handle) { return }
    try {
        if (Test-Path -LiteralPath $Handle.Marker -PathType Leaf) {
            try {
                $current=Get-Content -LiteralPath $Handle.Marker -Raw -Encoding UTF8 | ConvertFrom-Json
                if ([string]$current.owner -eq [string]$Handle.Owner) { Invoke-IoRetry { [IO.File]::Delete($Handle.Marker) } | Out-Null }
            }
            catch { Write-Warning 'Operation marker retained; the OS lock is still released.' }
        }
    }
    finally { try { $Handle.Stream.Unlock(0,1) } finally { $Handle.Stream.Dispose() } }
}
