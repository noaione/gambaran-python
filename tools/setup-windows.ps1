# Install the pinned dav1d with vcpkg and tell cargo where to find it. Run from a
# Visual Studio developer shell; in GitHub Actions the environment carries over
# to later steps.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true

$repo = Split-Path -Parent $PSScriptRoot
$vcpkgRoot = if ($env:VCPKG_INSTALLATION_ROOT) { $env:VCPKG_INSTALLATION_ROOT } else { 'C:\vcpkg' }
$installed = Join-Path $repo 'vcpkg_installed'
$triplet = 'x64-windows-static-md'
$vcpkg = Join-Path $vcpkgRoot 'vcpkg.exe'

$dav1dPc = Join-Path $installed "$triplet\lib\pkgconfig\dav1d.pc"
$pkgconfExe = Join-Path $installed 'x64-windows\tools\pkgconf\pkgconf.exe'

if (-not ((Test-Path $dav1dPc) -and (Test-Path $pkgconfExe))) {
    # The runner's checkout can be older than the manifest's baseline.
    $baseline = (Get-Content (Join-Path $repo 'vcpkg.json') -Raw | ConvertFrom-Json).'builtin-baseline'
    git -C $vcpkgRoot fetch --no-tags --depth=1 https://github.com/microsoft/vcpkg.git $baseline

    & $vcpkg install --triplet $triplet "--x-manifest-root=$repo" "--x-install-root=$installed"
    # dav1d-sys finds the library with pkg-config.
    & $vcpkg install 'pkgconf:x64-windows' --classic "--x-install-root=$installed"
}

$variables = @{
    PKG_CONFIG      = $pkgconfExe
    PKG_CONFIG_PATH = Join-Path $installed "$triplet\lib\pkgconfig"
}
foreach ($name in $variables.Keys) {
    Set-Item "env:$name" $variables[$name]
    if ($env:GITHUB_ENV) { "$name=$($variables[$name])" >> $env:GITHUB_ENV }
}
