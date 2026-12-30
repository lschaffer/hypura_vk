<#
.SYNOPSIS
  Builds the Windows release: signed MSIX (tray app + engine) and a portable zip.

.DESCRIPTION
  Output in dist\windows\ (attach these to a GitHub release):
    Hypura-<ver>-Windows-x64.msix   signed with a self-signed certificate
    Hypura-<ver>.cer                public certificate (users trust it once)
    Install-Hypura.ps1              trusts the .cer and installs the MSIX
    Hypura-<ver>-Windows-x64.zip    portable: unzip and run HypuraTray.exe

  Contents: HypuraTray.exe (self-contained .NET, no runtime install needed),
  hypura.exe (Vulkan engine), and the app-local Visual C++ runtime it needs.
  vulkan-1.dll comes with every current NVIDIA / AMD / Intel GPU driver.

  The signing key (packaging\windows\certs\hypura-selfsigned.pfx) is created on
  first use and must never be committed; reuse it for every release so users
  only trust the certificate once.

.EXAMPLE
  .\packaging\windows\build_windows_release.ps1
.EXAMPLE
  .\packaging\windows\build_windows_release.ps1 -Version 0.3.0 -SkipEngineBuild
#>
param(
    [string]$Version = "",                      # default: version from Cargo.toml
    [string]$Publisher = "CN=Hypura Self-Signed (Laszlo Schaeffer)",
    [string]$CertPath = "",                     # default: packaging\windows\certs\hypura-selfsigned.pfx
    [string]$CertPassword = $(if ($env:HYPURA_CERT_PASSWORD) { $env:HYPURA_CERT_PASSWORD } else { "hypura-selfsigned" }),
    [switch]$SkipEngineBuild,
    [switch]$SkipTrayBuild
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot\..\..").Path
$pkgDir = $PSScriptRoot
Set-Location $root

function Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }

# ---- version -----------------------------------------------------------------
if (-not $Version) {
    $Version = (Select-String -Path "$root\Cargo.toml" -Pattern '^version\s*=\s*"([^"]+)"' |
        Select-Object -First 1).Matches[0].Groups[1].Value
}
if ($Version -notmatch '^\d+\.\d+\.\d+$') { throw "Version must be major.minor.patch, got '$Version'" }
$msixVersion = "$Version.0"                     # MSIX needs four parts
$base = "Hypura-$Version"
Write-Host "Hypura $Version (MSIX $msixVersion)"

# ---- tools -------------------------------------------------------------------
$sdkBin = Get-ChildItem "${env:ProgramFiles(x86)}\Windows Kits\10\bin" -Directory |
    Where-Object { Test-Path "$($_.FullName)\x64\makeappx.exe" } |
    Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1
if (-not $sdkBin) { throw "Windows SDK (makeappx.exe / signtool.exe) not found." }
$makeappx = "$($sdkBin.FullName)\x64\makeappx.exe"
$signtool = "$($sdkBin.FullName)\x64\signtool.exe"

$crtDir = Get-ChildItem "$env:ProgramFiles\Microsoft Visual Studio\*\*\VC\Redist\MSVC\*\x64\Microsoft.VC*.CRT" -Directory -ErrorAction SilentlyContinue |
    Sort-Object FullName -Descending | Select-Object -First 1
if (-not $crtDir) { throw "Visual C++ redistributable folder (VC\Redist\MSVC\...\x64\Microsoft.VC*.CRT) not found." }

# ---- build -------------------------------------------------------------------
$out = "$root\dist\windows"
$stage = "$out\staging"
Remove-Item $stage -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force $stage, "$stage\Assets" | Out-Null

if (-not $SkipEngineBuild) {
    Step "Building hypura.exe (Vulkan, release)"
    cargo build --release
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
}
if (-not $SkipTrayBuild) {
    Step "Publishing HypuraTray (self-contained win-x64)"
    dotnet publish "$root\ui\HypuraTray" -c Release -r win-x64 --self-contained true `
        -p:PublishSingleFile=false -p:DebugType=none -o "$out\tray"
    if ($LASTEXITCODE -ne 0) { throw "dotnet publish failed" }
}

# ---- stage -------------------------------------------------------------------
Step "Staging package contents"
Copy-Item "$out\tray\*" $stage -Recurse -Force
Copy-Item "$root\target\release\hypura.exe" $stage -Force
foreach ($dll in 'msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll') {
    Copy-Item "$($crtDir.FullName)\$dll" $stage -Force
}
Copy-Item "$root\LICENSE" "$stage\LICENSE.txt" -Force -ErrorAction SilentlyContinue
@"
Hypura $Version for Windows (x64)

HypuraTray.exe  tray app: starts the server, dashboard, models, settings, log
hypura.exe      engine / CLI (hypura serve, hypura run, hypura bench, ...)

The tray starts 'hypura serve' on http://127.0.0.1:8700
  OpenAI API     http://127.0.0.1:8700/v1
  Web dashboard  http://127.0.0.1:8700/dashboard

Requires a GPU driver with Vulkan (current NVIDIA, AMD and Intel drivers).
Models: set the models folder in the tray's Settings (~/.ollama/models is
always scanned too). https://github.com/lschaffer/hypura_vk
"@ | Set-Content "$stage\README.txt" -Encoding utf8

# Logos generated like the tray icon: green circle with a white "H".
Add-Type -AssemblyName System.Drawing
function New-Logo([string]$path, [int]$size) {
    $bmp = New-Object System.Drawing.Bitmap $size, $size
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = 'AntiAlias'; $g.TextRenderingHint = 'AntiAliasGridFit'
    $g.Clear([System.Drawing.Color]::Transparent)
    $pad = [Math]::Max(1, [int]($size * 0.04))
    $g.FillEllipse((New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(46, 160, 67))), $pad, $pad, $size - 2 * $pad, $size - 2 * $pad)
    $font = New-Object System.Drawing.Font 'Segoe UI', ([single]($size * 0.5)), ([System.Drawing.FontStyle]::Bold), ([System.Drawing.GraphicsUnit]::Pixel)
    $fmt = New-Object System.Drawing.StringFormat; $fmt.Alignment = 'Center'; $fmt.LineAlignment = 'Center'
    $g.DrawString('H', $font, [System.Drawing.Brushes]::White, (New-Object System.Drawing.RectangleF 0, 0, $size, $size), $fmt)
    $g.Dispose(); $bmp.Save($path, [System.Drawing.Imaging.ImageFormat]::Png); $bmp.Dispose()
}
New-Logo "$stage\Assets\Square44x44Logo.png" 44
New-Logo "$stage\Assets\Square150x150Logo.png" 150
New-Logo "$stage\Assets\StoreLogo.png" 50

(Get-Content "$pkgDir\AppxManifest.xml" -Raw -Encoding utf8).
    Replace('$VERSION$', $msixVersion).Replace('$PUBLISHER$', $Publisher) |
    Set-Content "$stage\AppxManifest.xml" -Encoding utf8

# ---- certificate -------------------------------------------------------------
if (-not $CertPath) { $CertPath = "$pkgDir\certs\hypura-selfsigned.pfx" }
$securePwd = ConvertTo-SecureString $CertPassword -AsPlainText -Force
if (-not (Test-Path $CertPath)) {
    Step "Creating self-signed code-signing certificate ($Publisher)"
    New-Item -ItemType Directory -Force (Split-Path $CertPath) | Out-Null
    $cert = New-SelfSignedCertificate -Type Custom -Subject $Publisher -KeyUsage DigitalSignature `
        -FriendlyName "Hypura self-signed code signing" -CertStoreLocation Cert:\CurrentUser\My `
        -TextExtension @("2.5.29.37={text}1.3.6.1.5.5.7.3.3", "2.5.29.19={text}") -NotAfter (Get-Date).AddYears(5)
    Export-PfxCertificate -Cert $cert -FilePath $CertPath -Password $securePwd | Out-Null
    Remove-Item "Cert:\CurrentUser\My\$($cert.Thumbprint)"
}
$pfx = New-Object System.Security.Cryptography.X509Certificates.X509Certificate2 $CertPath, $CertPassword
if ($pfx.Subject -ne $Publisher) { throw "Certificate subject '$($pfx.Subject)' must equal -Publisher '$Publisher'." }

# ---- package & sign ----------------------------------------------------------
$msix = "$out\$base-Windows-x64.msix"
Remove-Item $msix, "$out\$base.cer", "$out\$base-Windows-x64.zip" -Force -ErrorAction SilentlyContinue
Step "Packing $([IO.Path]::GetFileName($msix))"
& $makeappx pack /d $stage /p $msix /o | Out-Null
if ($LASTEXITCODE -ne 0) { throw "makeappx failed" }

Step "Signing"
& $signtool sign /fd SHA256 /f $CertPath /p $CertPassword $msix
if ($LASTEXITCODE -ne 0) { throw "signtool failed" }
[IO.File]::WriteAllBytes("$out\$base.cer", $pfx.Export([System.Security.Cryptography.X509Certificates.X509ContentType]::Cert))
Copy-Item "$pkgDir\Install-Hypura.ps1" $out -Force

# ---- portable zip ------------------------------------------------------------
Step "Creating portable zip"
$zipStage = "$out\zip\$base-Windows-x64"
Remove-Item "$out\zip" -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force $zipStage | Out-Null
Get-ChildItem $stage -Exclude 'AppxManifest.xml', 'Assets' | Copy-Item -Destination $zipStage -Recurse
Compress-Archive -Path $zipStage -DestinationPath "$out\$base-Windows-x64.zip" -CompressionLevel Optimal
Remove-Item "$out\zip" -Recurse -Force

Step "Done"
Get-ChildItem $out -File | ForEach-Object { "{0,-40} {1,8:N1} MB" -f $_.Name, ($_.Length / 1MB) }
Write-Host "`nSHA256:"
Get-ChildItem $out -File | ForEach-Object { "{0}  {1}" -f (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower(), $_.Name }
