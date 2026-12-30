<#
.SYNOPSIS
  SSH tunnel to Hypura on a GPU pod; opens the web dashboard.

.DESCRIPTION
  Forwards a local port (default 8600) to Hypura's port 6000 on the pod and
  reconnects automatically if the connection drops. Port 6000 is not used
  locally because Chrome blocks it (ERR_UNSAFE_PORT).

  Clients use http://127.0.0.1:8600/v1 (OpenAI API) while this runs.
  Stop with Ctrl+C.

.EXAMPLE
  .\scripts\pod_tunnel.ps1
.EXAMPLE
  .\scripts\pod_tunnel.ps1 -SshPort 41234          # after a pod migration
.EXAMPLE
  .\scripts\pod_tunnel.ps1 -NoBrowser -LocalPort 8700
#>
param(
    [string]$PodHost = "81.27.69.178",
    [int]$SshPort = 32095,
    [int]$LocalPort = 8600,
    [int]$RemotePort = 6000,
    [string]$Key = "$env:USERPROFILE\.ssh\id_ed25519",
    [switch]$NoBrowser
)

$url = "http://127.0.0.1:$LocalPort"
$sshArgs = @(
    "root@$PodHost", "-p", $SshPort, "-i", $Key, "-N",
    "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6",
    "-o", "ExitOnForwardFailure=yes",
    "-L", "${LocalPort}:127.0.0.1:${RemotePort}"
)

Write-Host "Tunnel $url -> ${PodHost}:$SshPort (pod port $RemotePort)"
Write-Host "  Dashboard: $url/dashboard"
Write-Host "  OpenAI API: $url/v1"
Write-Host "Ctrl+C to stop."

$browserOpened = $NoBrowser.IsPresent
while ($true) {
    $proc = Start-Process ssh -ArgumentList $sshArgs -NoNewWindow -PassThru

    # Open the dashboard once the tunnel answers.
    if (-not $browserOpened) {
        for ($i = 0; $i -lt 30 -and -not $proc.HasExited; $i++) {
            Start-Sleep -Seconds 1
            try {
                Invoke-WebRequest "$url/api/version" -UseBasicParsing -TimeoutSec 3 | Out-Null
                Start-Process "$url/dashboard"
                $browserOpened = $true
                break
            } catch { }
        }
    }

    $proc.WaitForExit()
    if ($proc.ExitCode -eq 255) {
        Write-Host "$(Get-Date -Format HH:mm:ss) connection lost or refused (check pod IP/port); retrying in 5 s..."
    } else {
        Write-Host "$(Get-Date -Format HH:mm:ss) ssh exited ($($proc.ExitCode)); retrying in 5 s..."
    }
    Start-Sleep -Seconds 5
}
