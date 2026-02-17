# 使用虚拟环境运行脚本
# 用法: .\run.ps1 test_api.py  或  .\run.ps1 main.py

$script = $args[0]
if (-not $script) { $script = "main.py" }

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "Virtual environment not found. Run: .\setup_venv.ps1"
    exit 1
}

& $venvPython $script @args[1..$args.Length]
