# One-command launcher: Starts Local RTX 3050 FastAPI Backend + Free Public HTTPS Tunnel
# - Uses cloudflared (--protocol http2 for Egyptian ISPs) if already downloaded (>30 MB).
# - Pass -InstantSsh to skip downloading anything (0 MB) and open an instant HTTPS tunnel via Windows built-in OpenSSH!
#
# Usage:
#   .\scripts\start_backend_tunnel.ps1
#   .\scripts\start_backend_tunnel.ps1 -InstantSsh

param(
    [switch]$InstantSsh
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "================================================================" -ForegroundColor Cyan
Write-Host "  Qualora Local GPU Backend + Public HTTPS Tunnel Launcher" -ForegroundColor Cyan
Write-Host "================================================================" -ForegroundColor Cyan

Write-Host "[1/2] Starting FastAPI Backend on http://127.0.0.1:8000 (GPU Ready)..." -ForegroundColor Green
$BackendProc = Start-Process -FilePath ".\.venv\Scripts\uvicorn.exe" `
    -ArgumentList "backend.main:app", "--host", "127.0.0.1", "--port", "8000" `
    -PassThru -NoNewWindow

Start-Sleep -Seconds 3

try {
    $CloudflaredExe = Join-Path $RepoRoot ".venv\Scripts\cloudflared.exe"
    $SysCloudflared = Get-Command cloudflared -ErrorAction SilentlyContinue
    if ($SysCloudflared) {
        $CloudflaredExe = $SysCloudflared.Source
    }

    $HasValidCloudflared = (Test-Path $CloudflaredExe) -and ((Get-Item $CloudflaredExe).Length -gt 30MB)

    if ($InstantSsh) {
        Write-Host "[2/2] Opening ZERO-DOWNLOAD Instant HTTPS Tunnel via Windows SSH (copy the https://....lhr.life URL below)..." -ForegroundColor Green
        & ssh.exe -T -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -R 80:127.0.0.1:8000 nokey@localhost.run
    } else {
        if (-not $HasValidCloudflared) {
            Write-Host "Downloading portable Cloudflare Tunnel (~37 MB, one-time only) via fast curl.exe..." -ForegroundColor Yellow
            $PartFile = "$CloudflaredExe.part"
            $Url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
            & curl.exe -L --fail -o $PartFile $Url
            Move-Item -Path $PartFile -Destination $CloudflaredExe -Force
        }
        Write-Host "[2/2] Opening Cloudflare HTTPS Tunnel (copy the https://....trycloudflare.com URL below)..." -ForegroundColor Green
        & $CloudflaredExe tunnel --protocol http2 --url http://127.0.0.1:8000
    }
} finally {
    if ($BackendProc -and -not $BackendProc.HasExited) {
        Stop-Process -Id $BackendProc.Id -Force
    }
}
