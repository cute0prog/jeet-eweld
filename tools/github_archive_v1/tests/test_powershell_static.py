"""Static Windows-launcher contract checks, not a native PowerShell run."""
from pathlib import Path
import re
import unittest

PACKAGE = Path(__file__).resolve().parents[1]


def text(name):
    return (PACKAGE / name).read_text('utf-8-sig')


class PowerShellStaticTests(unittest.TestCase):
    def test_all_published_actions_have_exact_wrappers(self):
        actions = {'00_ARCHIVE_AND_PUSH.ps1': 'Publish', '01_PREVIEW.ps1': 'Prepare',
                   '02_PUSH_RETRY.ps1': 'Publish', '03_STATUS.ps1': 'Status'}
        for name, action in actions.items():
            source = text(name)
            self.assertIn("Action='" + action + "'", source)
            self.assertIn("'GITHUB_ARCHIVE.ps1'", source)
            self.assertIn('[Management.Automation.Language.Parser]::ParseFile', source)
            self.assertLess(source.index('$global:LASTEXITCODE=$null'), source.index('& $runner @arguments'))
            self.assertLess(source.index('& $runner @arguments'), source.index('$code=$LASTEXITCODE'))
            self.assertIn('if ($null -eq $code)', source)

    def test_main_uses_agreed_cli_root_and_repository(self):
        source = text('GITHUB_ARCHIVE.ps1')
        self.assertIn("'jeet_git_archive.cli'", source)
        for flag in ('--root', '--action', '--expected-repository', '--message'):
            self.assertIn("'" + flag + "'", source)
        self.assertIn("'cute0prog/jeet-eweld'", source)
        self.assertIn("[string]$Root = 'D:\\jeet_eweld'", source)
        self.assertIn("'eweld\\.venv_paper310\\Scripts\\python.exe'", source)
        self.assertIn("$codeRoot=Join-Path $PSScriptRoot 'payload'", source)

    def test_manifest_and_native_parser_run_before_python(self):
        source = text('GITHUB_ARCHIVE.ps1')
        main = source[source.index("try {\n    if ($env:OS"):]
        self.assertLess(main.index('Test-ArchiveNativeParser'), main.index('$exitCode=Invoke-ArchivePython'))
        self.assertLess(main.index('Test-ArchivePackage'), main.index('$exitCode=Invoke-ArchivePython'))
        for expected in ('PACKAGE_MANIFEST.json', 'Duplicate/case-colliding package path',
                         'Unsafe or recursive package path', 'Get-FileHash', 'Package SHA256 differs'):
            self.assertIn(expected, source)

    def test_native_exit_is_captured_immediately_and_not_hidden(self):
        source = text('GITHUB_ARCHIVE.ps1')
        start = source.index('function Invoke-ArchivePython')
        stop = source.index('function Write-ArchiveLauncherEvidence')
        native = source[start:stop]
        self.assertLess(native.index('$global:LASTEXITCODE=$null'), native.index('& $Executable @Arguments'))
        self.assertLess(native.index('& $Executable @Arguments'), native.index('$code=$LASTEXITCODE'))
        self.assertIn('return [int]$code', native)
        self.assertIn('$report.python_exit_code=[int]$exitCode', source)
        self.assertIn('if ($exitCode -eq 0) { $exitCode=1 }', source)

    def test_only_process_environment_is_changed_and_restored(self):
        source = text('GITHUB_ARCHIVE.ps1')
        self.assertIn("GetEnvironmentVariable($key,'Process')", source)
        self.assertIn("SetEnvironmentVariable($key,$savedEnvironment[$key],'Process')", source)
        self.assertIn("PYTHONDONTWRITEBYTECODE='1'", source)
        self.assertIn("PYTHONNOUSERSITE='1'", source)
        self.assertNotIn('GIT_TERMINAL_PROMPT', source)
        self.assertNotRegex(source, r'(?i)\$env:(?:HOME|CODEX_HOME)\s*=')

    def test_no_git_data_or_environment_mutation_in_powershell(self):
        sources = '\n'.join(p.read_text('utf-8-sig') for p in PACKAGE.glob('*.ps1'))
        for pattern in (r'\bMove-Item\b', r'\bRemove-Item\b', r'\[IO\.(?:File|Directory)\]::(?:Move|Replace|Delete)',
                        r'\bpip\s+install\b', r'\bgit\s+(?:reset|clean|add|commit|push|pull)\b',
                        r'\bInvoke-Expression\b', r'\bSet-ExecutionPolicy\b'):
            self.assertNotRegex(sources, re.compile(pattern, re.I))
        self.assertNotIn('09_GIT.ps1', text('GITHUB_ARCHIVE.ps1'))

    def test_no_gpu_process_checks_or_credential_dump(self):
        source = text('GITHUB_ARCHIVE.ps1')
        for pattern in (r'\bnvidia-smi\b', r'\bGet-Process\b', r'\bWin32_Process\b',
                        r'\bStop-Process\b', r'System\.Threading\.Mutex', r'Get-ChildItem\s+Env:',
                        r'\bgit\s+config\s+--list\b'):
            self.assertNotRegex(source, re.compile(pattern, re.I))
        self.assertIn('credential_values_recorded=$false', source)
        self.assertIn('UPLOAD_VERIFIED', source)

    def test_evidence_uses_unique_files_and_temp_fallback(self):
        source = text('GITHUB_ARCHIVE.ps1')
        self.assertIn('[Guid]::NewGuid()', source)
        self.assertIn('[IO.FileMode]::CreateNew', source)
        self.assertIn('[IO.Compression.ZipFile]::CreateFromDirectory', source)
        self.assertIn("'_fallback'", source)
        self.assertIn("'.local\\logs\\github_archive_launcher_'", source)
        self.assertIn('NOT_DETERMINED_BY_LAUNCHER', source)

    def test_all_scripts_ascii_for_windows_powershell_decoding(self):
        for path in PACKAGE.glob('*.ps1'):
            self.assertTrue(path.read_bytes().isascii(), path.name)


if __name__ == '__main__':
    unittest.main(verbosity=2)
