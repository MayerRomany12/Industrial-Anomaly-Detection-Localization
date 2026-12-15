# One-command launcher: Starts Local RTX 3050 FastAPI Backend + Free Public HTTPS Tunnel
# Usage:
#   .\scripts\start_backend_tunnel.ps1

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "================================================================" -ForegroundColor Cyan
Write-Host "  Qualora Local GPU Backend + Public HTTPS Tunnel Launcher" -ForegroundColor Cyan
Write-Host "================================================================" -ForegroundColor Cyan

# Check if cloudflared is installed; if not, download portable binary into .venv\Scripts\
$CloudflaredExe = Join-Path $RepoRoot ".venv\Scripts\cloudflared.exe"
$SysCloudflared = Get-Command cloudflared -ErrorAction SilentlyContinue
if ($SysCloudflared) {
    $CloudflaredExe = $SysCloudflared.Source
} elseif (-not (Test-Path $CloudflaredExe)) {
    Write-Host "[1/2] Downloading portable Cloudflare Tunnel (cloudflared.exe)..." -ForegroundColor Yellow
    $Url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
    Invoke-WebRequest -Uri $Url -OutFile $CloudflaredExe
}

Write-Host "[1/2] Starting FastAPI Backend on http://127.0.0.1:8000 (GPU Ready)..." -ForegroundColor Green
$BackendProc = Start-Process -FilePath ".\.venv\Scripts\uvicorn.exe" `
    -ArgumentList "backend.main:app", "--host", "127.0.0.1", "--port", "8000" `
    -PassThru -NoNewWindow

Start-Sleep -Seconds 3

Write-Host "[2/2] Opening Public HTTPS Tunnel (copy the https://....trycloudflare.com URL below into Vercel / Streamlit Cloud)..." -ForegroundColor Green
try {
    & $CloudflaredExe tunnel --url http://127.0.0.1:8000
} finally {
    if ($BackendProc -and -not $BackendProc.HasExited) {
        Stop-Process -Id $BackendProc.Id -Force
    }
}
