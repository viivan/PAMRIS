# PAMRIS 环境一键搭建脚本（Windows）
#
# 用法（默认：项目内 .venv，与环境名无关，最通用）：
#   .\setup_env.ps1
#
# 可选：使用 conda（环境名可自定）：
#   .\setup_env.ps1 -UseConda -EnvName myenv
#
# 效果：创建 python 3.12 环境 + 安装 torch 2.7.0+cu126 + numpy/matplotlib

param(
    [switch]$UseConda,           # 使用 conda 创建环境（默认用项目内 .venv）
    [string]$EnvName = "pamris_env"   # conda 环境名（仅 -UseConda 时生效）
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

if ($UseConda) {
    Write-Host "==> 创建 conda 环境 $EnvName (python 3.12) ..."
    conda create -n $EnvName python=3.12 -y
    conda activate $EnvName
    $PyExe = "python"
} else {
    Write-Host "==> 创建项目内虚拟环境 .venv (python 3.12) ..."
    python -m venv "$ProjectRoot\.venv"
    $PyExe = "$ProjectRoot\.venv\Scripts\python.exe"
    & $PyExe -m pip install --upgrade pip
}

Write-Host "==> 安装 PyTorch 2.7.0+cu126 (CUDA 12.6) ..."
& $PyExe -m pip install torch==2.7.0+cu126 --index-url https://download.pytorch.org/whl/cu126

Write-Host "==> 安装其余依赖 (numpy, matplotlib) ..."
& $PyExe -m pip install -r "$ProjectRoot\requirements.txt"

Write-Host ""
if ($UseConda) {
    Write-Host "完成。运行复现（先激活环境）："
    Write-Host "  conda activate $EnvName"
} else {
    Write-Host "完成。运行复现："
    Write-Host "  $PyExe $ProjectRoot\original\SystemPlatform.py"
}
