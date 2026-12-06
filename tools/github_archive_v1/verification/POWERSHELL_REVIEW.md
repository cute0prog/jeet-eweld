# GitHub archive PowerShell implementation review

The package contains five ASCII-only PowerShell scripts compatible in syntax design with Windows PowerShell 5.1 or later:

- `00_ARCHIVE_AND_PUSH.ps1`: Publish.
- `01_PREVIEW.ps1`: Prepare.
- `02_PUSH_RETRY.ps1`: Publish again using the Python engine's idempotent flow.
- `03_STATUS.ps1`: Status.
- `GITHUB_ARCHIVE.ps1`: shared native launcher.

The launcher passes `--root`, `--action`, `--expected-repository cute0prog/jeet-eweld` and `--message` to `python -B -u -m jeet_git_archive.cli`. It uses the existing workspace Python by default and changes only its process-scoped Python environment variables, restoring every saved value at the end. It does not install dependencies, change Git configuration, run Git operations itself, call the existing 09_GIT helper, relocate data, or inspect GPU processes.

Before Python starts, the user's native PowerShell parser checks all top-level PS1 files and the launcher verifies `PACKAGE_MANIFEST.json` file sizes and SHA256 values. Native process exit is reset then captured immediately, never inferred from a later reporting command. Nonzero Python exit survives report creation. A separate unique launcher summary and evidence ZIP are generated, with an OS temporary-directory fallback when ordinary logging is unavailable.

Git Credential Manager's browser interaction is not disabled. The launcher does not request or inspect credentials, print environment/configuration dumps, or construct authenticated remote URLs. Actual Git destination validation, source eligibility, commit and remote verification belong to the Python publisher. The launcher explicitly requires the Python `UPLOAD_VERIFIED` record before reporting actual upload completion.

`tests/test_powershell_static.py` contains nine stdlib unittest cases. All nine passed in the Linux build environment. Native Windows PowerShell execution was unavailable and has **not** been claimed. These static checks are not a substitute for the parser/actual command that will run on the user's PC.

The Korean README describes the single-command default, optional preview/retry/status, actual result/archive locations, preserved Git identity/branch, no-force conflict behavior, authenticated browser login when needed, and the distinction between local commit and remotely verified upload.

The delivery name and extraction folder are `JEET_EWELD_GITHUB_ARCHIVE_UPLOAD_V1`. The Python CLI adds a byte-verified copy of this package to `Root/tools/github_archive_v1` before Prepare/Publish, using add-only installation and identical-file reuse. This is implemented by the parent-owned Python CLI, not by a PowerShell mutation. The README provides the repository-local launcher path for later runs and states that Status does not install files. Existing experiment tools and the prior 09_GIT helper are not overwritten.
