param(
    [switch]$LocalOnly,
    [string]$RepoName = "agent-harness-lab",
    [string]$ResumeScript = "",
    [string[]]$ExtraForbiddenPatterns = @()
)

# Use Continue so native tools writing informational logs to stderr do not abort
# prematurely in Windows PowerShell 5.1; verify exit codes explicitly instead.
$ErrorActionPreference = "Continue"
$env:PYTHONUTF8 = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

function Assert-LastExit {
    param([string]$StepName)
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed ($StepName) with exit code $LASTEXITCODE"
    }
}

Write-Host "`n[1/6] Running unit tests..." -ForegroundColor Cyan
python -m unittest discover -s tests -v
Assert-LastExit "unittest"

Write-Host "`n[2/6] Running zero-key demo, SQLite replay verification, SFT/DPO export & eval..." -ForegroundColor Cyan
python -m agent_harness.cli demo --root $RepoRoot --embed-html (Join-Path $RepoRoot "web\agent_lab.html")
Assert-LastExit "cli demo"

python -m agent_harness.cli eval --out (Join-Path $RepoRoot "docs\benchmark.md") --json-out (Join-Path $RepoRoot "docs\benchmark.json")
Assert-LastExit "cli eval"

# Inject generated benchmark table into README.md between markers
$benchLines = Get-Content (Join-Path $RepoRoot "docs\benchmark.md") -Encoding UTF8 | Where-Object { $_ -match '^\|' }
$benchTable = ($benchLines -join "`n").Trim()
$readmePath = Join-Path $RepoRoot "README.md"
$readmeText = Get-Content $readmePath -Raw -Encoding UTF8
$pattern = '(?s)<!-- BENCHMARK_START -->.*?<!-- BENCHMARK_END -->'
$replacement = "<!-- BENCHMARK_START -->`n$benchTable`n<!-- BENCHMARK_END -->"
$updatedReadme = [regex]::Replace($readmeText, $pattern, $replacement)
[System.IO.File]::WriteAllText($readmePath, $updatedReadme, (New-Object System.Text.UTF8Encoding($false)))
Write-Host "Updated README.md benchmark table from docs/benchmark.md" -ForegroundColor Green

Write-Host "`n[3/6] Capturing headless browser screenshots of web/agent_lab.html..." -ForegroundColor Cyan
$browserCandidates = @(
    "C:\Program Files\Google\Chrome\Application\chrome.exe",
    "C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe",
    "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "C:\Program Files\Microsoft\Edge\Application\msedge.exe"
)
$browserPath = $browserCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $browserPath) {
    throw "Could not find Chrome or Edge executable for headless screenshot capture."
}

$assetsDir = Join-Path $RepoRoot "docs\assets"
New-Item -ItemType Directory -Force -Path $assetsDir | Out-Null
$htmlUri = ([System.Uri](Join-Path $RepoRoot "web\agent_lab.html")).AbsoluteUri

function Invoke-HeadlessScreenshot {
    param(
        [string]$BrowserExe,
        [string]$TargetUrl,
        [string]$OutPath,
        [string]$Label
    )
    if (Test-Path $OutPath) {
        Remove-Item -Force $OutPath
    }
    $tmpProfile = Join-Path $env:TEMP ("agent_harness_ss_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
    New-Item -ItemType Directory -Force -Path $tmpProfile | Out-Null
    try {
        $argsList = @(
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--user-data-dir=$tmpProfile",
            "--window-size=1440,960",
            "--virtual-time-budget=2000",
            "--screenshot=$OutPath",
            $TargetUrl
        )
        # Chrome/Edge is a Windows GUI subsystem binary; Start-Process -Wait ensures
        # PowerShell waits for screenshot completion instead of returning immediately.
        $proc = Start-Process -FilePath $BrowserExe -ArgumentList $argsList -Wait -PassThru -NoNewWindow
        if ($proc.ExitCode -ne 0) {
            throw "Step failed (screenshot $Label) with exit code $($proc.ExitCode)"
        }
        if (-not (Test-Path $OutPath) -or (Get-Item $OutPath).Length -eq 0) {
            throw "Expected screenshot not created: $OutPath"
        }
    } finally {
        Remove-Item -Recurse -Force $tmpProfile -ErrorAction SilentlyContinue
    }
}

$overviewPng = Join-Path $assetsDir "agent_lab_overview.png"
Invoke-HeadlessScreenshot -BrowserExe $browserPath -TargetUrl "${htmlUri}?tab=overview" -OutPath $overviewPng -Label "overview"

$exportPng = Join-Path $assetsDir "agent_lab_export.png"
Invoke-HeadlessScreenshot -BrowserExe $browserPath -TargetUrl "${htmlUri}?tab=export" -OutPath $exportPng -Label "export"

Write-Host "Captured screenshots:`n - $overviewPng`n - $exportPng" -ForegroundColor Green

$gifScript = Join-Path $RepoRoot "scripts\build_demo_gif.py"
if ((Test-Path $gifScript) -and (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Host "Building animated walkthrough GIF..." -ForegroundColor Cyan
    python $gifScript
    Assert-LastExit "build_demo_gif"
}

Write-Host "`n[4/6] Optional local resume PDF rebuild..." -ForegroundColor Cyan
if ($ResumeScript -and (Test-Path $ResumeScript)) {
    python $ResumeScript
    Assert-LastExit "build_resume_pdf"
} else {
    Write-Host "No -ResumeScript provided (skipped)." -ForegroundColor Yellow
}

Write-Host "`n[5/6] Running sanitization scan..." -ForegroundColor Cyan
$forbiddenPatterns = @(
    "192\.168\.\d+\.\d+",
    "sk-[A-Za-z0-9]{20,}",
    "gh[opsu]_[A-Za-z0-9]{20,}",
    "C:\\Users\\"
) + $ExtraForbiddenPatterns
$scanFiles = Get-ChildItem -Path $RepoRoot -Recurse -File | Where-Object {
    $_.FullName -notmatch '\\\.git\\' -and
    $_.FullName -notmatch '\\__pycache__\\' -and
    $_.FullName -notmatch '\\exports\\' -and
    $_.Name -ne "verify_and_publish.ps1" -and
    $_.Extension -in @(".py", ".md", ".html", ".json", ".toml", ".ps1")
}
foreach ($f in $scanFiles) {
    $content = Get-Content $f.FullName -Raw -Encoding UTF8
    foreach ($pat in $forbiddenPatterns) {
        if ($content -match $pat) {
            throw "Sanitization check failed! Found pattern '$pat' in $($f.FullName)"
        }
    }
}
Write-Host "Sanitization scan passed cleanly." -ForegroundColor Green

if ($LocalOnly) {
    Write-Host "`n[6/6] -LocalOnly specified, skipping GitHub push." -ForegroundColor Yellow
    exit 0
}

Write-Host "`n[6/6] Committing and pushing to GitHub (wofeishenling/$RepoName)..." -ForegroundColor Cyan
if (-not (Test-Path (Join-Path $RepoRoot ".git"))) {
    git init -b main
    Assert-LastExit "git init"
}

git add .
Assert-LastExit "git add"

$status = git status --porcelain
if ($status) {
    git commit -m "feat: initial agent-harness-lab release with offline replay UI and SFT/DPO export"
    Assert-LastExit "git commit"
} else {
    Write-Host "Working tree clean, skipping commit." -ForegroundColor Yellow
}

gh auth status
Assert-LastExit "gh auth status"

$remotes = @(git remote)
if ($remotes -notcontains "origin") {
    gh repo create $RepoName --public --source . --remote origin --push --description "Lightweight stdlib ReAct Agent Harness with Point-in-Time isolation, closed-set citations, 4-layer token budget, offline diagnostic UI, and SFT/DPO export."
    Assert-LastExit "gh repo create --push"
} else {
    git push -u origin main
    Assert-LastExit "git push"
}

Write-Host "`nAll steps completed! Repo: https://github.com/wofeishenling/$RepoName" -ForegroundColor Green
