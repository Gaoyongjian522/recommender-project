@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
title 推荐系统 - 一键启动
cd /d "%~dp0"

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

echo ============================================
echo   电商推荐系统 Web 演示 - 一键启动
echo ============================================
echo.

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "VENVPY=%ROOT%\.venv\Scripts\python.exe"

REM ---------- 1) 定位可用解释器（优先已有 .venv，其次本机 3.9~3.13） ----------
set "PYEXE="
if exist "%VENVPY%" (
    "%VENVPY%" -c "import sys" >nul 2>&1
    if !errorlevel! equ 0 set "PYEXE=%VENVPY%"
)

if not defined PYEXE (
    for %%V in (3.12 3.11 3.10 3.13 3.9) do (
        if not defined PYEXE (
            for /f "delims=" %%P in ('py -%%V -c "import sys;print(sys.executable)" 2^>nul') do set "PYEXE=%%P"
        )
    )
)

if not defined PYEXE (
    where python >nul 2>nul
    if !errorlevel! equ 0 set "PYEXE=python"
)

if not defined PYEXE (
    echo [错误] 未检测到 Python 3.9 ~ 3.13。
    echo        请安装 Python 3.12（安装时务必勾选 "Add Python to PATH"）后重试：
    echo        https://www.python.org/downloads/
    echo.
    pause
    exit /b 1
)

set "PYVER=unknown"
for /f "tokens=2" %%V in ('"%PYEXE%" --version 2^>^&1') do set "PYVER=%%V"
echo [1/4] 使用 Python !PYVER!
echo        !PYEXE!

REM ---------- 2) 准备虚拟环境 ----------
if /i "!PYEXE!"=="%VENVPY%" (
    echo [2/4] 虚拟环境 .venv 已就绪，跳过
    goto :DEPS
)

echo [2/4] 正在创建虚拟环境 .venv ...（约 10 秒）
"%PYEXE%" -m venv "%ROOT%\.venv"
if errorlevel 1 (
    echo [错误] 虚拟环境创建失败，请确认 Python 安装完整。
    pause
    exit /b 1
)
set "PYEXE=%VENVPY%"

:DEPS
REM ---------- 3) 依赖自检 + 安装 ----------
"%PYEXE%" -c "import flask, pandas, numpy, scipy, sklearn" >nul 2>&1
if not errorlevel 1 (
    echo [3/4] 依赖已就绪
    goto :START
)

echo [3/4] 首次运行，正在安装依赖（约 1-3 分钟）...
"%PYEXE%" -m pip install --upgrade pip -q -i https://pypi.tuna.tsinghua.edu.cn/simple
"%PYEXE%" -m pip install -r "%ROOT%\requirements.txt" -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 (
    echo [提示] 清华镜像失败，改用阿里云镜像重试...
    "%PYEXE%" -m pip install -r "%ROOT%\requirements.txt" -i https://mirrors.aliyun.com/pypi/simple/
)

"%PYEXE%" -c "import flask, pandas, numpy, scipy, sklearn" >nul 2>&1
if errorlevel 1 (
    echo.
    echo [错误] 依赖安装不完整，无法启动。可手动执行：
    echo        "!PYEXE!" -m pip install -r "%ROOT%\requirements.txt"
    echo.
    pause
    exit /b 1
)

:START
REM ---------- 4) 启动服务 ----------
set "HOST=127.0.0.1"
if defined RECO_HOST set "HOST=%RECO_HOST%"
set "PORT=5000"
if defined RECO_PORT set "PORT=%RECO_PORT%"

echo [4/4] 正在启动服务：加载数据与模型约需 20-40 秒...
echo        浏览器将自动打开 http://%HOST%:%PORT%/login
echo        关闭本窗口即可停止服务。
echo.

if defined RS_NO_BROWSER goto :SKIPBROWSER
start "" cmd /c "timeout /t 15 /nobreak >nul && start http://127.0.0.1:%PORT%/login"
:SKIPBROWSER

"%PYEXE%" "%ROOT%\app.py"

echo.
echo 服务已停止。
pause
