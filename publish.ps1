# Run from PowerShell after installing/authenticating GitHub CLI (gh).
# Default is private; pass -Public explicitly for a public repo.
param([switch]$Public)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (-not (Get-Command gh -ErrorAction SilentlyContinue)) { throw 'GitHub CLI required: https://cli.github.com/' }
$owner = gh api user --jq '.login'
if ($LASTEXITCODE -ne 0) { throw 'Run gh auth login first.' }
if ($owner -ne 'KangZe-ctrl') { throw "Authenticated as $owner, expected KangZe-ctrl." }
if (Test-Path .git) { throw 'Existing Git repository detected; publish manually to avoid overwriting a remote.' }
git init -b main
if ($LASTEXITCODE -ne 0) { throw 'git init failed' }
git add .
if ($LASTEXITCODE -ne 0) { throw 'git add failed' }
git commit -m 'Initial GCN multiview clustering implementation'
if ($LASTEXITCODE -ne 0) { throw 'git commit failed; check Git identity settings.' }
$visibility = if ($Public) { '--public' } else { '--private' }
gh repo create "$owner/gcn-multiview-clustering" $visibility --source . --remote origin --push
if ($LASTEXITCODE -ne 0) { throw 'Repository creation or push failed; inspect GitHub CLI output.' }
