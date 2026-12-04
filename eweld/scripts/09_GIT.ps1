[CmdletBinding()]
param(
    [ValidateSet('Status','Save','Push','Pull')][string]$Action='Status',
    [string]$Root='D:\jeet_eweld',
    [string]$Message='Prepare EWELD separate workspace',
    [string]$MessageFile,
    [string]$AuthorName,
    [string]$AuthorEmail,
    [switch]$NonInteractive
)
$ErrorActionPreference='Stop'
$workspaceWriteLock=$null
try {
    . (Join-Path $PSScriptRoot '..\..\tools\COMMON.ps1')
    $paths=Assert-InstalledRoot $Root $PSScriptRoot
    if ($MessageFile) {
        $messageFull=Get-FullLocalPath $MessageFile 'MessageFile'
        $localPrefix=$paths.Local.TrimEnd('\')+'\'
        if (-not $messageFull.StartsWith($localPrefix,[StringComparison]::OrdinalIgnoreCase)) { throw 'Commit message file must be in this workspace .local directory.' }
        Assert-NoReparse $messageFull
        $Message=[IO.File]::ReadAllText($messageFull,(New-Object Text.UTF8Encoding($false,$true)))
    }
    Assert-ExpectedRepository $paths.Repo
    if ($Action -ne 'Status') { $workspaceWriteLock=Enter-WorkspaceWriteLock $paths.Root ('Git'+$Action) }
    $git=Get-GitExe
    function Read-Git([string[]]$ArgsList) { return (Invoke-Capture $git (@('-c','core.quotepath=false','-C',$paths.Repo)+$ArgsList)) }
    function Assert-CodePath([string]$Path) {
        if ($Path.StartsWith('"') -or $Path -match "[`r`n`t]") { throw 'A Git path uses escaping/control characters and needs manual review before saving or uploading.' }
        if ($Path -match '(^|/)(inputs|cache|results|preparation|checkpoints|predictions|\.local|\.venv[^/]*|venv|envs|site-packages|node_modules|local_config|transfer|vea)(/|$)' -or
            $Path -match '\.(pt|pth|ckpt|npz|npy|parquet|feather|pkl|pickle|zip|7z|tar|gz|sqlite|db)$' -or
            $Path -match '(^|/)U[0-9]+\.csv$' -or $Path -match '(^|/)(local\.json|\.env)$') {
            throw ('A data/environment/result file is included; Git operation stopped without changing your commits: '+$Path)
        }
    }
    function Assert-PushDestinationAndObjects {
        $urls=Read-Git @('remote','get-url','--push','--all','origin')
        if ($urls.ExitCode -ne 0 -or -not $urls.Text.Trim()) { throw 'Cannot determine the explicit Git Push destination.' }
        foreach ($url in ($urls.Text -split "`n")) {
            if ((Get-NormalRemote $url) -ne (Get-NormalRemote $script:ExpectedRemote)) { throw 'An origin Push URL differs from the requested cute0prog/jeet-eweld repository. No Push was attempted.' }
        }
        $headTree=Read-Git @('ls-tree','-r','-l','HEAD')
        if ($headTree.ExitCode -ne 0) { throw 'Cannot inspect committed source paths before Push.' }
        foreach ($line in ($headTree.Text -split "`n")) {
            if (-not $line) { continue }
            if ($line -notmatch '^[0-9]+ blob [0-9a-f]+ +([0-9]+)\t(.*)$') { throw 'A non-file or unrecognized Git entry needs review before Push.' }
            $size=[int64]$Matches[1];$path=$Matches[2]
            Assert-CodePath $path
            if ($size -gt 8MB) { throw ('Large committed file needs review before Git upload: '+$path) }
        }
        # Inspect outgoing history too: deleting a large/raw file from HEAD alone
        # does not remove its bytes from a commit that has not yet been pushed.
        $history=Read-Git @('rev-list','--objects','HEAD','--not','--remotes=origin')
        if ($history.ExitCode -ne 0) { throw 'Cannot inspect outgoing Git history before Push.' }
        $checked=@{}
        foreach ($line in ($history.Text -split "`n")) {
            if ($line -match '^([0-9a-f]+) (.+)$') {
                $object=$Matches[1];$path=$Matches[2]
                Assert-CodePath $path
                if (-not $checked.ContainsKey($object)) {
                    $size=Read-Git @('cat-file','-s',$object)
                    if ($size.ExitCode -ne 0 -or $size.Text.Trim() -notmatch '^[0-9]+$') { throw 'Cannot inspect an outgoing Git object size.' }
                    if ([int64]$size.Text.Trim() -gt 8MB) { throw ('Large object remains in outgoing Git history; review is required: '+$path) }
                    $checked[$object]=$true
                }
            }
        }
    }
    $state=Read-Git @('status','--porcelain=v1','--untracked-files=all')
    if ($state.ExitCode -ne 0) { throw 'Cannot inspect Git working tree.' }
    if ($Action -eq 'Status') {
        Invoke-GitChecked $paths.Repo @('status','--short','--branch') | Out-Null
        $head=Read-Git @('rev-parse','--verify','HEAD')
        if ($head.ExitCode -eq 0) { Invoke-GitChecked $paths.Repo @('log','-5','--oneline') | Out-Null }
        else { Write-Host 'No commit yet. Use Save after reviewing the prepared source files.' }
        exit 0
    }
    if ($Action -eq 'Pull' -or $Action -eq 'Push') {
        if ($state.Text.Trim()) { throw 'Working tree is not clean. Save or review your changes first; no files were reset or deleted.' }
        $branch=Read-Git @('symbolic-ref','--quiet','--short','HEAD')
        if ($branch.ExitCode -ne 0 -or -not $branch.Text.Trim()) { throw 'Detached HEAD is not handled automatically. Select the intended branch first.' }
        $head=Read-Git @('rev-parse','--verify','HEAD')
        if ($head.ExitCode -ne 0) { throw 'No local commit exists. Save before the first Push; an empty repository has nothing to Pull.' }
        if ($Action -eq 'Pull') { Invoke-GitChecked $paths.Repo @('pull','--ff-only','origin',$branch.Text.Trim()) | Out-Null }
        else { Assert-PushDestinationAndObjects;Invoke-GitChecked $paths.Repo @('push','-u','origin',$branch.Text.Trim()) | Out-Null }
        Write-Host ('Git '+$Action+' complete. Data/results/environments are transferred separately.')
        exit 0
    }
    # Positive source paths avoid passing ignored data directories to Git add.
    # The same allowlist also protects an index left partly staged by a prior attempt.
    $saveDirectoryPaths=@('tools','eweld/code','eweld/scripts','eweld/configs','eweld/environment','eweld/docs','eweld/tests')
    $saveFilePaths=@('eweld/SOURCE_PROVENANCE.json','eweld/.gitattributes','.gitignore','.gitattributes','README_KO.md','README.md','LICENSE','LICENSE.txt')
    function Test-SaveCodePath([string]$Path) {
        if ($Path -in $saveFilePaths) { return $true }
        foreach ($directory in $saveDirectoryPaths) {
            if ($Path.StartsWith($directory+'/',[StringComparison]::Ordinal)) { return $true }
        }
        return $false
    }
    $staged=Read-Git @('diff','--cached','--name-only')
    if ($staged.ExitCode -ne 0) { throw 'Cannot inspect staged files.' }
    foreach ($path in ($staged.Text -split "`n")) {
        if (-not $path) { continue }
        Assert-CodePath $path
        if (-not (Test-SaveCodePath $path)) {
            Write-Host ('Save blocked staged path: '+$path)
            throw 'Unrelated staged files exist. This EWELD helper will not commit another owner''s changes.'
        }
    }
    foreach ($setting in @(@('user.name',$AuthorName),@('user.email',$AuthorEmail))) {
        $key=$setting[0];$value=$setting[1]
        $current=Read-Git @('config','--get',$key)
        if (-not $value -and $current.ExitCode -eq 0 -and $current.Text.Trim()) { continue }
        if (-not $value) {
            if ($NonInteractive) { throw ('Missing Git '+$key+'. Provide -AuthorName and -AuthorEmail; no identity was invented.') }
            $value=Read-Host ('Enter Git '+$key+' for this repository (not a password/token)')
        }
        if ([string]::IsNullOrWhiteSpace($value) -or $value -match "[`r`n]" -or $value.Contains([char]34)) { throw ('Git '+$key+' must be nonempty and contain no newline or double quote in this PowerShell 5.1 helper. Existing identity was preserved.') }
        Invoke-GitChecked $paths.Repo @('config','--local',$key,$value) | Out-Null
    }
    $head=Read-Git @('rev-parse','--verify','HEAD')
    if ($head.ExitCode -ne 0) {
        $branches=Read-Git @('branch','--remotes')
        if ($branches.Text.Trim()) { throw 'Remote branches exist but no local checkout is selected. No branch was guessed.' }
        Invoke-GitChecked $paths.Repo @('symbolic-ref','HEAD','refs/heads/main') | Out-Null
    }
    $toStage=New-Object System.Collections.Generic.List[string]
    foreach ($candidate in ($saveDirectoryPaths+$saveFilePaths)) {
        $known=Read-Git @('ls-files','--error-unmatch','--',$candidate)
        if ((Test-Path -LiteralPath (Join-Path $paths.Root $candidate)) -or $known.ExitCode -eq 0) { $toStage.Add($candidate) }
    }
    # Reject accidental data tracking BEFORE changing the index.
    $candidates=Read-Git @('ls-files','--cached','--others','--exclude-standard')
    if ($candidates.ExitCode -ne 0) { throw 'Cannot inspect code candidates before saving.' }
    foreach ($path in ($candidates.Text -split "`n")) {
        if ($path -and ($path.StartsWith('eweld/') -or $path.StartsWith('tools/'))) { Assert-CodePath $path }
    }
    if ($toStage.Count -eq 0) { throw 'No allowed EWELD source paths were found; no files were staged.' }
    Invoke-GitChecked $paths.Repo (@('add','--all','--')+$toStage.ToArray()) | Out-Null
    $files=Read-Git @('diff','--cached','--name-only','--diff-filter=ACMR')
    if ($files.ExitCode -ne 0) { throw 'Cannot inspect staged payload.' }
    foreach ($path in ($files.Text -split "`n")) {
        if (-not $path) { continue }
        Assert-CodePath $path
        $absolute=Join-Path $paths.Repo $path
        if ((Get-Item -LiteralPath $absolute).Length -gt 8MB) { throw ('Large staged file needs review before Git upload: '+$path) }
    }
    $all=Read-Git @('diff','--cached','--name-only')
    if ($all.ExitCode -ne 0) { throw 'Cannot inspect the complete staged payload.' }
    foreach ($path in ($all.Text -split "`n")) {
        if (-not $path) { continue }
        Assert-CodePath $path
        if (-not (Test-SaveCodePath $path)) { throw 'A staged path is outside the EWELD source allowlist; existing index entries were preserved for review.' }
    }
    if (-not $all.Text.Trim()) { Write-Host 'Nothing new to save. Existing commits were preserved.';exit 0 }
    if ([string]::IsNullOrWhiteSpace($Message)) { throw 'Commit message is empty.' }
    Invoke-GitChecked $paths.Repo @('diff','--cached','--stat') | Out-Null
    # A UTF-8 message file preserves quotes/newlines on PowerShell 5.1.
    $messageFile=Join-Path $paths.Local ('logs\git_message_'+[Guid]::NewGuid().ToString('N')+'.txt')
    Write-AtomicBytes $messageFile ((New-Object Text.UTF8Encoding($false)).GetBytes($Message+"`n"))
    Invoke-GitChecked $paths.Repo @('commit','--file',$messageFile) | Out-Null
    Write-Host 'Local commit saved. GitHub has not been updated. Run this script with -Action Push when ready.'
    exit 0
}
catch { Write-Error $_ -ErrorAction Continue; exit 1 }

finally { if ($null -ne $workspaceWriteLock) { Exit-WorkspaceWriteLock $workspaceWriteLock } }
