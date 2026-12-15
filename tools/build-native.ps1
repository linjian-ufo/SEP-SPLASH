param([int]$Jobs=8,[switch]$TestKernels,[switch]$HeadBench,[string]$BuildName='cuda89-release')
$ErrorActionPreference='Stop'
$env:VSLANG='1033'  # Keep Ninja's MSVC include scanner consistent on localized Windows.
$root = Split-Path $PSScriptRoot
if (!$env:INCLUDE -or !(Get-Command rc.exe -ErrorAction SilentlyContinue)) {
  $vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
  & "$vs\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
}
$env:CUDA_PATH = Join-Path $root '.cuda\v13.5'
$env:PATH = "$env:CUDA_PATH\bin;$env:CUDA_PATH\bin\x64;$env:CUDA_PATH\nvvm\bin;$env:CUDA_PATH\nvvm\bin\x64;$env:PATH"
$env:CUDACXX = "$env:CUDA_PATH\bin\nvcc.exe"
if ($BuildName -notmatch '^[a-zA-Z0-9_-]+$') {throw 'Invalid build directory name'}
$build = Join-Path $root "build\$BuildName"
if(!(Test-Path $env:CUDACXX)){throw 'Run python tools/fetch_cuda.py first.'}
# CMake caches absolute source paths. Reconfigure once after moving this project.
$cacheArgs = @()
$cacheFile = Join-Path $build 'CMakeCache.txt'
if (Test-Path -LiteralPath $cacheFile) {
    $entry = Select-String -LiteralPath $cacheFile -Pattern '^CMAKE_HOME_DIRECTORY:INTERNAL=' | Select-Object -First 1
    if ($entry -and ([IO.Path]::GetFullPath(($entry.Line -split '=',2)[1]) -ne (Join-Path $root 'native'))) {
        $cacheArgs = @('--fresh')
    }
}
& cmake @cacheArgs -S "$root\native" -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 "-DCUDAToolkit_ROOT=$env:CUDA_PATH" "-DCMAKE_CUDA_COMPILER=$env:CUDACXX"
if ($LASTEXITCODE) {throw 'CMake configure failed'}
& python "$PSScriptRoot\msvc_includes.py" $build
if ($LASTEXITCODE) {throw 'MSVC dependency scanner setup failed'}
$targets=@('splash_cuda')
if ($TestKernels) {$targets+=@('splash_ple_test','check_tiles','check_layer','check_dense','check_hc','check_quant','check_qsa','check_iq','check_gate','check_fp8','check_scan','check_gqa','check_route','check_gdn','check_head','check_fold')}
if ($TestKernels) {$targets+='splash_video_test'}
if ($HeadBench) {$targets+='splash_head_bench'}
& cmake --build $build --target @targets -j $Jobs
if ($LASTEXITCODE) {throw 'CUDA build failed'}
if ($TestKernels) {
  & "$build\splash_video_test.exe"
  if ($LASTEXITCODE) {throw 'CUDA temporal patch verification failed'}
  & "$build\splash_ple_test.exe"
  if ($LASTEXITCODE) {throw 'CUDA PLE verification failed'}
  $arch=(& nvidia-smi --query-gpu=compute_cap --format=csv,noheader | Select-Object -First 1)
  if ($arch -eq '8.9') {
    foreach ($test in @('check_tiles','check_layer','check_dense','check_hc','check_quant','check_qsa','check_iq','check_gate','check_fp8','check_scan','check_gqa','check_route','check_gdn','check_head','check_fold')) {
      & (Join-Path $build ($test+'.exe'))
      if ($LASTEXITCODE) {throw "SM89 verification failed in $test"}
    }
    & "$build\check_layer.exe" packed
    if ($LASTEXITCODE) {throw 'Packed layout verification failed'}
  } else {
    Write-Warning 'Skipped native GPU execution tests. An SM89 GPU is required.'
  }
}
