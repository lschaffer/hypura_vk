<#
.SYNOPSIS
  Installs Hypura from the MSIX next to this script.

.DESCRIPTION
  The MSIX is signed with a self-signed certificate. Windows only installs it
  after that certificate is trusted, so this script
    1. imports Hypura-*.cer into LocalMachine\TrustedPeople (one admin prompt),
    2. installs (or updates) Hypura-*-Windows-x64.msix for the current user.

  Run from the folder containing the downloaded files:
    powershell -ExecutionPolicy Bypass -File .\Install-Hypura.ps1
#>
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

$msix = Get-ChildItem $here -Filter 'Hypura-*-Windows-x64.msix' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
$cer  = Get-ChildItem $here -Filter 'Hypura-*.cer' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $msix -or -not $cer) {
    throw "Put Install-Hypura.ps1, Hypura-<version>-Windows-x64.msix and Hypura-<version>.cer in the same folder."
}

$cert = New-Object System.Security.Cryptography.X509Certificates.X509Certificate2 $cer.FullName
$trusted = Get-ChildItem Cert:\LocalMachine\TrustedPeople | Where-Object Thumbprint -eq $cert.Thumbprint
if (-not $trusted) {
    Write-Host "Trusting the Hypura signing certificate ($($cert.Subject)) - Windows will ask for admin rights..."
    $cmd = "Import-Certificate -FilePath '$($cer.FullName)' -CertStoreLocation Cert:\LocalMachine\TrustedPeople | Out-Null"
    $p = Start-Process powershell -Verb RunAs -Wait -PassThru -ArgumentList '-NoProfile', '-Command', $cmd
    if ($p.ExitCode -ne 0) { throw "Importing the certificate failed (exit $($p.ExitCode))." }
}

Write-Host "Installing $($msix.Name)..."
Add-AppxPackage -Path $msix.FullName -ForceUpdateFromAnyVersion
Write-Host ""
Write-Host "Done. Start 'Hypura' from the Start menu (tray icon), or run 'hypura' in a new terminal."
Write-Host "Web dashboard: tray menu -> Open Web Dashboard (http://127.0.0.1:8700/dashboard)."
