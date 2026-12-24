[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'

if ($env:TAURI_ENV_ARCH -and $env:TAURI_ENV_ARCH -ne 'x86_64') {
    throw 'The bundled Windows Python distribution targets x64.'
}

$version = '3.15.3'
$archiveName = "python-${version}-amd64.zip"
# PythonCore x64 from https://www.python.org/ftp/python/3.15.3/windows-3.15.3.json
$archiveSha256 = 'dbc2e800084e725942726e67cc8d9e65574b3c8287f3f09bb89429a8ac284307'
$toolsDir = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../apps/studio/src-tauri/tools')).Path
$runtimeDir = Join-Path $toolsDir "python-core-${version}-amd64"

function Test-WindowsPythonDistribution([string] $Directory) {
    $interpreter = Join-Path $Directory 'python.exe'
    $actualVersion = & $interpreter -I -B -c 'import ensurepip, sqlite3, ssl, sys, venv; print(sys.version.split()[0])'
    if ($LASTEXITCODE -ne 0 -or $actualVersion -ne $version) {
        throw "Python $version failed validation at $interpreter."
    }
    Write-Host "Python $actualVersion is ready at $Directory."
}

if (Test-Path -LiteralPath $runtimeDir -PathType Container) {
    Test-WindowsPythonDistribution $runtimeDir
    return
}

$stagingDir = Join-Path $toolsDir ('.python-staging-' + [Guid]::NewGuid().ToString('N'))
$archive = Join-Path $stagingDir $archiveName
$unpacked = Join-Path $stagingDir 'runtime'

New-Item -ItemType Directory -Path $stagingDir | Out-Null
try {
    $ProgressPreference = 'SilentlyContinue'
    Invoke-WebRequest -UseBasicParsing -Uri "https://www.python.org/ftp/python/$version/$archiveName" -OutFile $archive
    if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $archiveSha256) {
        throw "SHA-256 verification failed for $archiveName."
    }

    Expand-Archive -LiteralPath $archive -DestinationPath $unpacked
    Test-WindowsPythonDistribution $unpacked
    [System.IO.Directory]::Move($unpacked, $runtimeDir)
}
finally {
    $resolvedStaging = (Resolve-Path -LiteralPath $stagingDir).Path
    if ([System.IO.Path]::GetDirectoryName($resolvedStaging) -eq $toolsDir) {
        Remove-Item -LiteralPath $resolvedStaging -Recurse -Force
    }
}
