# Reproducible, isolated Windows build. PowerShell 7, Python 3.11+, MSVC, Ninja, CMake and Rust.
param(
    [ValidateRange(1,32)][int]$Jobs=6,
    [switch]$Offline,
    [switch]$NoStage,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$BuildName='cuda89-release'
)
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot
Push-Location -LiteralPath $root
try {
    if (!(Test-Path -LiteralPath '.cuda\v13.5\bin\nvdisasm.exe') -or
        !(Test-Path -LiteralPath '.cuda\v13.5\bin\nvcc.exe') -or
        !(Test-Path -LiteralPath '.cuda\v13.5\bin\x64\cublasLt64_13.dll')) {
        if ($Offline) {throw 'Isolated CUDA SDK missing. Run tools\fetch_cuda.py once with network access.'}
        & python -X utf8 tools\fetch_cuda.py
        if ($LASTEXITCODE) {throw 'Could not prepare CUDA 13.5 Update 1'}
    }
    $lock=@('--locked')
    if ($Offline) {$lock += '--offline'}
    & cargo test --release @lock
    if ($LASTEXITCODE) {throw 'Rust tests failed'}
    & cargo build --release @lock
    if ($LASTEXITCODE) {throw 'Rust build failed'}
    & pwsh -NoProfile -File tools\build-native.ps1 -Jobs $Jobs -BuildName $BuildName -TestKernels
    if ($LASTEXITCODE) {throw 'CUDA build or kernel checks failed'}
    if (!$NoStage) {
        $dest=Join-Path $root 'dist\splash.exe'
        if (Get-Process -Name 'splash' -ErrorAction SilentlyContinue | Where-Object Path -EQ $dest) {
            throw 'Splash is running. Stop the local server before staging the new binaries.'
        }
        & python -X utf8 tools\stage.py $BuildName
        if ($LASTEXITCODE) {throw 'Runtime staging failed'}
        & '.\dist\splash.exe' --version
        if ($LASTEXITCODE) {throw 'Executable check failed'}
    }
} finally {
    Pop-Location
}
