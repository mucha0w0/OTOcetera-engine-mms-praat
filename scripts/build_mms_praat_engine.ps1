# MMS+Praat エンジン（otocetera.mms.praat）のランタイム・モデル取得と
# .otcex 梱包。OTOcetera-engine-mms-praat リポジトリのビルドスクリプト。
# エンジン一式（.otcex の中身）はリポジトリ直下の engine/ にある。
#
#   powershell -File scripts/build_mms_praat_engine.ps1
#   powershell -File scripts/build_mms_praat_engine.ps1 -PrepareEngineDir
#
# -PrepareEngineDir は .otcex を作る代わりに、python.zip と
# hub/checkpoints/model.pt を engine/ へ置く
# （開発用。engine/ フォルダごと本体の engines\ へ手動配置して、
# 本体から選ぶ確認に使う）。
# どちらも gitignore 対象で、リポジトリには入らない。
#
# 依存の版はここで固定する。torch / torchaudio と Python は旧梱包
# （requirements-release.txt）の実績値。numpy / soundfile /
# praat-parselmouth は旧梱包では下限のみだったため、互換範囲で固定した
# （根拠は engine/README.md）。

param(
    [string]$OutputDir = "",
    [string]$CacheDir = "",
    [string]$PythonVersion = "3.12.10",
    [string]$ModelUrl = "https://dl.fbaipublicfiles.com/mms/torchaudio/ctc_alignment_mling_uroman/model.pt",
    [string]$ModelPath = "",
    # TODO(宿題): モデル SHA256 の固定値がまだ無い。実機で一度取得した
    # model.pt の SHA256（実行時に表示される）を確認し、ここへ既定値として
    # 固定すること。固定するまでは、取得元が差し替わってもサイズ下限
    # チェックしか効かない。CI（release.yml）もこの既定値に依存する。
    [string]$ModelSha256 = "20ef12963ab4924bef49ac4fc7f58ad5da2ee43b2c11bc8c853c9b90ecdbc680",
    [switch]$PrepareEngineDir,
    [switch]$ReuseRuntime
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$engineSource = Join-Path $root "engine"
if (-not $OutputDir) { $OutputDir = Join-Path $root "dist" }
if (-not $CacheDir) { $CacheDir = Join-Path ([IO.Path]::GetTempPath()) "otocetera-mms-praat-build" }
New-Item -ItemType Directory -Path $CacheDir -Force | Out-Null

# 固定する依存。torch / torchaudio は CPU 版（サイズを抑える）。
$TorchVersion = "2.8.0+cpu"  # torchaudio 2.9 で MMS_FA が削除されたため 2.8 系に留める
$TorchIndexUrl = "https://download.pytorch.org/whl/cpu"
$PinnedPackages = @(
    "numpy==2.2.6",
    "soundfile==0.13.1",
    "praat-parselmouth==0.4.6"
)
# 導入時上限（ENGINE_API / PluginPackage）。展開後合計 2GiB、2000 件。
$MaxExpandedBytes = 2GB
$MaxEntries = 2000
$MinModelBytes = 1000000000

function Invoke-Native {
    param([scriptblock]$Command, [string]$Failure)
    & $Command | Out-Host
    if ($LASTEXITCODE -ne 0) {
        throw $Failure
    }
}

function Save-Utf8([string]$Path, [string]$Text) {
    $utf8 = New-Object System.Text.UTF8Encoding $false
    [IO.File]::WriteAllText($Path, $Text, $utf8)
}

function Remove-Pycache([string]$Path) {
    if (-not (Test-Path $Path)) { return }
    Get-ChildItem $Path -Recurse -Directory -Filter __pycache__ |
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
}

function Get-Manifest {
    $path = Join-Path $engineSource "manifest.json"
    $manifest = Get-Content $path -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($manifest.id -ne "otocetera.mms.praat") { throw "manifest の id が想定と違います。" }
    if ($manifest.apiVersion -ne 1) { throw "manifest の apiVersion が 1 ではありません。" }
    if (-not $manifest.version) { throw "manifest に version がありません。" }
    return $manifest
}

function Install-EmbedPython {
    param([string]$Destination)
    if (Test-Path $Destination) {
        Remove-Item $Destination -Recurse -Force
    }
    New-Item -ItemType Directory -Path $Destination | Out-Null

    $zip = Join-Path $CacheDir "python-$PythonVersion-embed-amd64.zip"
    if (-not (Test-Path $zip)) {
        $url = "https://www.python.org/ftp/python/$PythonVersion/python-$PythonVersion-embed-amd64.zip"
        Invoke-Native { curl.exe --ssl-no-revoke -L --fail --retry 5 --retry-delay 2 -o $zip $url } "Python をダウンロードできませんでした。"
    }
    Expand-Archive -Path $zip -DestinationPath $Destination -Force

    $pth = Get-ChildItem $Destination -Filter "python*._pth" | Select-Object -First 1
    $stdlib = Get-ChildItem $Destination -Filter "python*.zip" | Select-Object -First 1
    if (-not $pth -or -not $stdlib) {
        throw "埋め込み Python の形が想定と違います。"
    }
    # "." は runtime フォルダ。エンジンフォルダは bootstrap.py が
    # PYTHONPATH で渡し、engine.py も sys.path へ足す。
    # ._pth があると PYTHONPATH は無視されるため、site-packages の
    # .pth フックで足し直す（stage_release.ps1 と同じ手）。
    $lines = @($stdlib.Name, ".", "", "Lib\site-packages", "import site")
    Save-Utf8 $pth.FullName (($lines -join "`n") + "`n")

    $python = Join-Path $Destination "python.exe"
    $getPip = Join-Path $CacheDir "get-pip.py"
    if (-not (Test-Path $getPip)) {
        Invoke-Native { curl.exe --ssl-no-revoke -L --fail --retry 5 --retry-delay 2 -o $getPip "https://bootstrap.pypa.io/get-pip.py" } "pip をダウンロードできませんでした。"
    }

    $savedPath = $env:PYTHONPATH
    $savedHome = $env:PYTHONHOME
    $env:PYTHONPATH = $null
    $env:PYTHONHOME = $null
    $env:PYTHONUTF8 = "1"
    $env:PYTHONNOUSERSITE = "1"
    try {
        Invoke-Native { & $python $getPip } "pip を入れられませんでした。"
        Invoke-Native {
            & $python -m pip install --disable-pip-version-check `
                --index-url $TorchIndexUrl "torch==$TorchVersion" "torchaudio==$TorchVersion"
        } "torch / torchaudio を入れられませんでした。"
        Invoke-Native {
            & $python -m pip install --disable-pip-version-check @PinnedPackages
        } "依存を入れられませんでした。"
    }
    finally {
        $env:PYTHONPATH = $savedPath
        $env:PYTHONHOME = $savedHome
    }

    $hook = Join-Path $Destination "Lib\site-packages\otocetera-pythonpath.pth"
    $hookLine = 'import os, sys; extra = os.environ.get("PYTHONPATH") or ""; extra and [sys.path.append(item) for item in extra.split(os.pathsep) if item and item not in sys.path]'
    Save-Utf8 $hook ($hookLine + "`n")
    Remove-Pycache $Destination
    return $python
}

function Test-RuntimeImports {
    param([string]$Python)
    $savedPath = $env:PYTHONPATH
    $env:PYTHONPATH = $engineSource
    try {
        Invoke-Native {
            & $Python -c "import torch, torchaudio, parselmouth, numpy, soundfile; from torchaudio.pipelines import MMS_FA; import precision, align_mms; print(torch.__version__, torchaudio.__version__, numpy.__version__)"
        } "同梱ランタイムで依存を読み込めませんでした。"
    }
    finally {
        $env:PYTHONPATH = $savedPath
    }
}

function New-PythonZip {
    param([string]$RuntimeDir, [string]$Destination)
    if (Test-Path $Destination) { Remove-Item $Destination -Force }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::CreateFromDirectory(
        $RuntimeDir, $Destination, [IO.Compression.CompressionLevel]::Optimal, $false)
}

function Get-Model {
    param([string]$Destination)
    $dir = Split-Path -Parent $Destination
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
    if ($ModelPath) {
        if (-not (Test-Path $ModelPath)) { throw "ModelPath がありません: $ModelPath" }
        Copy-Item $ModelPath $Destination -Force
    }
    elseif (Test-Path $Destination) {
        Write-Host "モデルは取得済みのものを使います: $Destination"
    }
    else {
        $partial = "$Destination.partial"
        Invoke-Native { curl.exe --ssl-no-revoke -L --fail --retry 5 --retry-delay 2 -o $partial $ModelUrl } "モデルをダウンロードできませんでした。"
        Move-Item $partial $Destination -Force
    }
    $size = (Get-Item $Destination).Length
    if ($size -lt $MinModelBytes) {
        throw "モデルが小さすぎます（$size bytes）。取得が途中で切れている可能性があります。"
    }
    $hash = (Get-FileHash $Destination -Algorithm SHA256).Hash.ToLowerInvariant()
    Write-Host "model.pt: $size bytes, sha256=$hash"
    if ($ModelSha256) {
        if ($hash -ne $ModelSha256.ToLowerInvariant()) {
            throw "モデルの SHA256 が想定と違います。"
        }
    }
    else {
        Write-Warning "モデルの SHA256 が固定されていません（宿題）。上の sha256 を確認してスクリプトの既定値へ固定してください。"
    }
    return $hash
}

function Test-LicenseNotices {
    param([string]$PythonZip, [string]$NoticesPath)
    # 同梱ランタイム側のライセンス表示が python.zip 内に残っているか。
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $archive = [IO.Compression.ZipFile]::OpenRead($PythonZip)
    try {
        $names = @($archive.Entries | ForEach-Object { $_.FullName.Replace("\", "/") })
    }
    finally {
        $archive.Dispose()
    }
    if ($names -notcontains "LICENSE.txt") {
        throw "python.zip に Python の LICENSE.txt がありません。"
    }
    foreach ($package in @("torch", "torchaudio", "praat_parselmouth", "numpy", "soundfile")) {
        $found = $names | Where-Object {
            $_ -match "^Lib/site-packages/$package-[^/]+\.dist-info/(licenses/)?(LICENSE|COPYING|NOTICE)"
        }
        if (-not $found) {
            throw "python.zip に $package のライセンス表示がありません。"
        }
    }
    $notices = Get-Content $NoticesPath -Raw -Encoding UTF8
    if ($notices -notmatch "CC-BY-NC") {
        throw "THIRD_PARTY_NOTICES.txt に MMS モデルの CC-BY-NC 表示がありません。"
    }
}

function Write-ThirdPartyNotices {
    param([string]$Destination, [string]$ModelHash)
    $text = @"
Third-party notices for the otocetera.mms.praat engine
======================================================

MMS model weights (hub/checkpoints/model.pt)
--------------------------------------------
Massively Multilingual Speech (MMS) forced-alignment model weights,
as packaged by torchaudio (MMS_FA bundle).
Pratap et al., "Scaling Speech Technology to 1,000+ Languages", 2023.
Licensed under the Creative Commons Attribution-NonCommercial 4.0
International License (CC-BY-NC 4.0):
https://creativecommons.org/licenses/by-nc/4.0/
model.pt sha256: $ModelHash

Bundled runtime (python.zip)
----------------------------
Python, PyTorch (torch / torchaudio), Parselmouth / Praat, NumPy and
soundfile are bundled in python.zip. Their license texts are kept
inside python.zip (LICENSE.txt and each package's dist-info).
Parselmouth and Praat are licensed under the GNU General Public
License version 3 or later.
"@
    Save-Utf8 $Destination ($text + "`n")
}

function Test-PackageLimits {
    param([string]$PackagePath)
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $archive = [IO.Compression.ZipFile]::OpenRead($PackagePath)
    try {
        $entries = @($archive.Entries)
        $expanded = ($entries | Measure-Object -Property Length -Sum).Sum
        $topLevels = @($entries | ForEach-Object { ($_.FullName.Replace("\", "/") -split "/")[0] } | Select-Object -Unique)
    }
    finally {
        $archive.Dispose()
    }
    Write-Host ("entries: {0}, expanded: {1:N1} MiB" -f $entries.Count, ($expanded / 1MB))
    if ($topLevels.Count -ne 1 -or $topLevels[0] -ne "otocetera.mms.praat") {
        throw ".otcex の最上位が otocetera.mms.praat フォルダ 1 つになっていません。"
    }
    if ($entries.Count -gt $MaxEntries) {
        throw "エントリ数が上限 $MaxEntries 件を超えています。"
    }
    if ($expanded -gt $MaxExpandedBytes) {
        throw "展開後サイズが上限 2GiB を超えています。"
    }
}

$manifest = Get-Manifest
$runtimeDir = Join-Path $CacheDir "runtime"
$pythonZip = Join-Path $CacheDir "python.zip"
if ($ReuseRuntime -and (Test-Path $pythonZip)) {
    Write-Host "python.zip は取得済みのものを使います: $pythonZip"
}
else {
    $python = Install-EmbedPython $runtimeDir
    Test-RuntimeImports $python
    New-PythonZip $runtimeDir $pythonZip
    Write-Host ("python.zip: {0:N1} MiB" -f ((Get-Item $pythonZip).Length / 1MB))
}
$modelCache = Join-Path $CacheDir "hub\checkpoints\model.pt"
$modelHash = Get-Model $modelCache

if ($PrepareEngineDir) {
    Copy-Item $pythonZip (Join-Path $engineSource "python.zip") -Force
    $modelDir = Join-Path $engineSource "hub\checkpoints"
    New-Item -ItemType Directory -Path $modelDir -Force | Out-Null
    Copy-Item $modelCache (Join-Path $modelDir "model.pt") -Force
    Write-Host "エンジンフォルダへ配置しました: $engineSource"
    return
}

$stageRoot = Join-Path $CacheDir "stage"
$stage = Join-Path $stageRoot "otocetera.mms.praat"
if (Test-Path $stageRoot) { Remove-Item $stageRoot -Recurse -Force }
New-Item -ItemType Directory -Path $stage -Force | Out-Null
$sourceFiles = @(
    "manifest.json", "bootstrap.py", "engine.py", "precision.py",
    "align_mms.py", "praat_refine.py", "cv_edge.py", "segment.py",
    "features.py", "breath.py", "parser.py", "phones.py", "spans.py",
    "wavload.py", "README.md"
)
foreach ($name in $sourceFiles) {
    $path = Join-Path $engineSource $name
    if (-not (Test-Path $path)) { throw "エンジンのファイルがありません: $name" }
    Copy-Item $path (Join-Path $stage $name)
}
Copy-Item $pythonZip (Join-Path $stage "python.zip")
$stageModelDir = Join-Path $stage "hub\checkpoints"
New-Item -ItemType Directory -Path $stageModelDir -Force | Out-Null
Copy-Item $modelCache (Join-Path $stageModelDir "model.pt")
Write-ThirdPartyNotices (Join-Path $stage "THIRD_PARTY_NOTICES.txt") $modelHash
foreach ($name in @("LICENSE", "NOTICE")) {
    $path = Join-Path $root $name
    if (-not (Test-Path $path)) { throw "ライセンス表示がありません: $name" }
    Copy-Item $path (Join-Path $stage $name)
}
Test-LicenseNotices (Join-Path $stage "python.zip") (Join-Path $stage "THIRD_PARTY_NOTICES.txt")

New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
$package = Join-Path $OutputDir "otocetera.mms.praat.otcex"
if (Test-Path $package) { Remove-Item $package -Force }
Add-Type -AssemblyName System.IO.Compression.FileSystem
# python.zip と model.pt は圧縮済みなので、梱包は無圧縮で速くする。
[IO.Compression.ZipFile]::CreateFromDirectory(
    $stageRoot, $package, [IO.Compression.CompressionLevel]::NoCompression, $false)
Test-PackageLimits $package
Write-Host ("{0} (version {1}, {2:N1} MiB)" -f $package, $manifest.version, ((Get-Item $package).Length / 1MB))
