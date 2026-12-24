<#
.SYNOPSIS
  Package 3DGS Studio into a slimmed Core app + separable AI-Pack archive (zip or tar.gz).

.DESCRIPTION
  Produces two decoupled release artifacts inside `dist-release/` (never mutating `apps/studio/src-tauri/tools/`):
    1. Core bundle staging (`Core/` + Tauri release exe + python/ + slimmed brush/colmap/ffmpeg)
    2. `3DGS-Studio-AI-Pack.zip` (or `.tar.gz`) containing slimmed `ai_python/`, `ai_cache/checkpoints/`,
       and `ai_pack_manifest.json` with SHA-256 checksums for online CDN hosting or offline delivery.
#>
param(
    [string]$OutputDir = "",
    [ValidateSet("zip", "tgz")]
    [string]$Format = "zip",
    [switch]$SkipCoreBuild,
    [switch]$SkipAiPack,
    [switch]$NoSlim
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$StudioDir = Join-Path $RepoRoot "apps\studio"
$SrcTools = Join-Path $StudioDir "src-tauri\tools"
if (-not $OutputDir) {
    $OutputDir = Join-Path $RepoRoot "dist-release"
}
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

function Remove-IfExists([string]$PathToRemove) {
    if (Test-Path -LiteralPath $PathToRemove) {
        Remove-Item -LiteralPath $PathToRemove -Recurse -Force -ErrorAction SilentlyContinue
    }
}

function Copy-Tree([string]$Src, [string]$Dst, [string[]]$ExcludeFiles = @()) {
    New-Item -ItemType Directory -Force -Path $Dst | Out-Null
    $exclude = @()
    if ($ExcludeFiles.Count) { $exclude = @('/XF') + $ExcludeFiles }
    & robocopy $Src $Dst /E /NFL /NDL /NJH /NJS /NC /NS @exclude | Out-Null
    if ($LASTEXITCODE -ge 8) {
        throw "robocopy failed copying $Src -> $Dst (exit=$LASTEXITCODE)"
    }
}

if (-not $SkipCoreBuild) {
    Write-Host "[1/4] Building Core release binary (pnpm tauri build --no-bundle)..." -ForegroundColor Cyan
    Push-Location $RepoRoot
    try {
        & pnpm tauri build --no-bundle
        if ($LASTEXITCODE -ne 0) {
            throw "pnpm tauri build --no-bundle failed (exit=$LASTEXITCODE)"
        }
    } finally {
        Pop-Location
    }

    $CoreDir = Join-Path $OutputDir "Core"
    Remove-IfExists $CoreDir
    New-Item -ItemType Directory -Force -Path (Join-Path $CoreDir "tools") | Out-Null

    $ReleaseDir = Join-Path $StudioDir "src-tauri\target\release"
    Get-ChildItem $ReleaseDir -Filter "*.exe" | ForEach-Object {
        Copy-Item $_.FullName (Join-Path $CoreDir $_.Name) -Force
    }
    Copy-Tree (Join-Path $StudioDir "src-tauri\python") (Join-Path $CoreDir "python")
    Remove-IfExists (Join-Path $CoreDir "python\__pycache__")

    foreach ($toolName in @("brush", "colmap", "ffmpeg")) {
        $srcTool = Join-Path $SrcTools $toolName
        if (Test-Path $srcTool) {
            Copy-Tree $srcTool (Join-Path $CoreDir "tools\$toolName")
        }
    }

    if (-not $NoSlim) {
        Get-ChildItem (Join-Path $CoreDir "tools\colmap") -Recurse -File -Include "*_test.exe","*.pdb" -ErrorAction SilentlyContinue | Remove-Item -Force
        Get-ChildItem (Join-Path $CoreDir "tools\ffmpeg") -Recurse -File -Include "ffplay.exe","ffprobe.exe" -ErrorAction SilentlyContinue | Remove-Item -Force
    }
    Write-Host "Core staging ready: $CoreDir" -ForegroundColor Green
}

if (-not $SkipAiPack) {
    Write-Host "[2/4] Staging AI-Pack..." -ForegroundColor Cyan
    $AiStaging = Join-Path $OutputDir "_ai_pack_staging"
    Remove-IfExists $AiStaging
    New-Item -ItemType Directory -Force -Path $AiStaging | Out-Null

    $SrcAiPy = Join-Path $SrcTools "ai_python"
    $SrcAiCache = Join-Path $SrcTools "ai_cache\checkpoints"
    if (-not (Test-Path $SrcAiPy)) { throw "Missing $SrcAiPy" }
    if (-not (Test-Path $SrcAiCache)) { throw "Missing $SrcAiCache" }

    Copy-Tree $SrcAiPy (Join-Path $AiStaging "ai_python")
    # Research-only MASt3R files must be supplied independently.
    Copy-Tree $SrcAiCache (Join-Path $AiStaging "ai_cache\checkpoints") -ExcludeFiles @("MASt3R*")

    if (-not $NoSlim) {
        Write-Host "[3/4] Slimming non-inference caches and static headers inside AI-Pack staging..." -ForegroundColor Cyan
        Get-ChildItem (Join-Path $AiStaging "ai_python") -Recurse -Directory -Filter "__pycache__" -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force
        Remove-IfExists (Join-Path $AiStaging "ai_python\Lib\site-packages\torch\include")
        Get-ChildItem (Join-Path $AiStaging "ai_python\Lib\site-packages\torch") -Recurse -File -Include "*.lib","*.h","*.hpp","*.cuh" -ErrorAction SilentlyContinue | Remove-Item -Force
        foreach ($unusedPkg in @("pandas","matplotlib","fontTools","contourpy","kiwisolver","cycler","pyparsing","python_dateutil","pytz","tzdata","setuptools","pip")) {
            Remove-IfExists (Join-Path $AiStaging "ai_python\Lib\site-packages\$unusedPkg")
        }
    }

    $ckptManifest = @{}
    Get-ChildItem (Join-Path $AiStaging "ai_cache\checkpoints") -File | ForEach-Object {
        $ckptManifest[$_.Name] = @{
            sizeBytes = $_.Length
            sha256 = (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        }
    }
    $manifestObj = @{
        schemaVersion = 1
        createdAt = [DateTime]::UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ")
        slimmed = (-not $NoSlim)
        checkpoints = $ckptManifest
    } | ConvertTo-Json -Depth 5
    Set-Content -Path (Join-Path $AiStaging "ai_pack_manifest.json") -Value $manifestObj -Encoding UTF8

    $ext = if ($Format -eq "tgz") { "tar.gz" } else { "zip" }
    $ArchivePath = Join-Path $OutputDir "3DGS-Studio-AI-Pack.$ext"
    Remove-IfExists $ArchivePath
    Write-Host "[4/4] Compressing $ArchivePath (this may take a few minutes for ~10 GB payload)..." -ForegroundColor Cyan
    Push-Location $AiStaging
    try {
        if ($Format -eq "tgz") {
            & tar -czf $ArchivePath "ai_python" "ai_cache" "ai_pack_manifest.json"
        } else {
            & tar -a -cf $ArchivePath "ai_python" "ai_cache" "ai_pack_manifest.json"
        }
        if ($LASTEXITCODE -ne 0) {
            throw "tar archive creation failed (exit=$LASTEXITCODE)"
        }
    } finally {
        Pop-Location
    }

    $hash = (Get-FileHash $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant()
    Set-Content -Path "$ArchivePath.sha256.txt" -Value "$hash  $(Split-Path -Leaf $ArchivePath)" -Encoding UTF8
    $sizeGb = [math]::Round((Get-Item $ArchivePath).Length / 1GB, 3)
    Remove-IfExists $AiStaging
    Write-Host "AI-Pack created: $ArchivePath ($sizeGb GB, sha256=$hash)" -ForegroundColor Green
}
