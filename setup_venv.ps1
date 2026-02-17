# 创建虚拟环境并安装依赖
# 在 PowerShell 中运行: .\setup_venv.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (Test-Path .venv) {
    Write-Host "Removing existing .venv..."
    Remove-Item -Recurse -Force .venv
}

Write-Host "Creating virtual environment..."
python -m venv .venv

Write-Host "Installing dependencies..."
.\.venv\Scripts\pip.exe install -r requirements.txt

Write-Host "Done. Activate with: .\.venv\Scripts\Activate.ps1"
