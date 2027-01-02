<#
.SYNOPSIS
  Audio Dataset Studio 一键启动脚本 (Windows 10 / PowerShell 7)
.EXAMPLE
  .\start.ps1
  .\start.ps1 -Port 8001
  .\start.ps1 -UseUv
  .\start.ps1 -NoBrowser
#>
[CmdletBinding()]
param(
    [int]$Port = 8000,
    [string]$BindHost = "127.0.0.1",
    [switch]$UseUv,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

Set-Location -LiteralPath $PSScriptRoot

$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:AUDIO_STUDIO_HOST = $BindHost
$env:AUDIO_STUDIO_PORT = "$Port"

$url = "http://${BindHost}:${Port}"

# 1. Resolve Python runtime (prefer existing .venv -> working system python -> uv sync)
$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$pythonExe = $null
$runtimeDesc = ""

function Test-StudioDeps([string]$ExePath) {
    try {
        & $ExePath -c "import numpy, scipy, soundfile, parselmouth, pyloudnorm, fastapi, uvicorn" 2>$null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

if (-not $UseUv -and (Test-Path -LiteralPath $venvPython) -and (Test-StudioDeps $venvPython)) {
    $pythonExe = $venvPython
    $runtimeDesc = "项目虚拟环境 (.venv)"
} elseif (-not $UseUv) {
    $sysPy = Get-Command python -ErrorAction SilentlyContinue
    if ($sysPy -and (Test-StudioDeps $sysPy.Source)) {
        $pythonExe = $sysPy.Source
        $runtimeDesc = "系统全局 Python"
    }
}

if (-not $pythonExe) {
    $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($uvCmd) {
        if (-not (Test-Path -LiteralPath $venvPython) -or $UseUv) {
            Write-Host "[依赖] 正在通过 uv 同步锁定依赖 (uv sync --locked --no-dev)..." -ForegroundColor Cyan
            if (Test-Path -LiteralPath (Join-Path $PSScriptRoot "uv.lock")) {
                & uv sync --locked --no-dev
            } else {
                & uv sync --no-dev
            }
            if ($LASTEXITCODE -ne 0) {
                Write-Host "[错误] uv sync 执行失败，请检查网络或代理设置。" -ForegroundColor Red
                exit 1
            }
        }
        $pythonExe = $venvPython
        $runtimeDesc = "uv 锁定虚拟环境 (.venv)"
    } else {
        Write-Host "[错误] 未找到可用的 Python 依赖环境，也未检测到 uv。" -ForegroundColor Red
        Write-Host "       方式 A（推荐）: 安装 uv 后执行 uv sync --locked --no-dev" -ForegroundColor Yellow
        Write-Host "       方式 B（兼容）: Python 3.11 下执行 pip install -r requirements.txt" -ForegroundColor Yellow
        exit 1
    }
}

$pyVer = (& $pythonExe -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')").Trim()
Write-Host "[环境] Python $pyVer [$runtimeDesc] ($pythonExe)" -ForegroundColor Cyan

# 2. Check if port is already serving Audio Dataset Studio or occupied
$clientHost = if ($BindHost -eq "0.0.0.0") { "127.0.0.1" } elseif ($BindHost -eq "::") { "[::1]" } else { $BindHost }
$url = "http://${clientHost}:${Port}"
$probeHost = if ($BindHost -eq "0.0.0.0") { "127.0.0.1" } else { $BindHost }
$listener = Get-NetTCPConnection -LocalAddress $probeHost -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if (-not $listener) {
    $listener = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
}

if ($listener) {
    try {
        $iwrParams = @{ Uri = "$url/api/tasks"; TimeoutSec = 2; UseBasicParsing = $true; ErrorAction = "Stop" }
        if ((Get-Command Invoke-WebRequest).Parameters.ContainsKey("NoProxy")) { $iwrParams["NoProxy"] = $true }
        $resp = Invoke-WebRequest @iwrParams
        if ($resp.StatusCode -eq 200) {
            Write-Host "[提示] Audio Dataset Studio 已在 $url 运行，正在为你打开浏览器..." -ForegroundColor Green
            if (-not $NoBrowser) {
                Start-Process $url
            }
            exit 0
        }
    } catch {
        Write-Host "[错误] 端口 $Port 已被其他程序占用（PID: $($listener.OwningProcess -join ', ')）。" -ForegroundColor Red
        Write-Host "       可用其他端口启动： .\start.ps1 -Port 8001" -ForegroundColor Yellow
        exit 1
    }
}

# 3. Auto-open browser once server becomes reachable
$openerJob = $null
if (-not $NoBrowser) {
    $jobCmd = if (Get-Command Start-ThreadJob -ErrorAction SilentlyContinue) { "Start-ThreadJob" } else { "Start-Job" }
    $openerJob = & $jobCmd -ScriptBlock {
        param($TargetUrl)
        for ($i = 0; $i -lt 60; $i++) {
            Start-Sleep -Milliseconds 250
            try {
                $iwrParams = @{ Uri = "$TargetUrl/api/tasks"; TimeoutSec = 1; UseBasicParsing = $true; ErrorAction = "Stop" }
                if ((Get-Command Invoke-WebRequest).Parameters.ContainsKey("NoProxy")) { $iwrParams["NoProxy"] = $true }
                $r = Invoke-WebRequest @iwrParams
                if ($r.StatusCode -eq 200) {
                    Start-Process $TargetUrl
                    break
                }
            } catch {
                # Wait until uvicorn finishes binding
            }
        }
    } -ArgumentList $url
}

Write-Host "[启动] 正在启动 Audio Dataset Studio ($url) ..." -ForegroundColor Green
Write-Host "[提示] 按 Ctrl + C 可随时安全停止服务。" -ForegroundColor DarkGray

try {
    $launcherArgs = @("launcher.py", "--host", $BindHost, "--port", "$Port")
    if ($NoBrowser) { $launcherArgs += "--no-browser" }
    & $pythonExe @launcherArgs
} finally {
    if ($openerJob) {
        Stop-Job -Job $openerJob -ErrorAction SilentlyContinue
        Remove-Job -Job $openerJob -Force -ErrorAction SilentlyContinue
    }
}
