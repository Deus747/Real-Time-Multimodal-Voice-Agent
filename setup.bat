@echo off
setlocal EnableExtensions EnableDelayedExpansion

cd /d "%~dp0"
set "REPO_ROOT=%CD%"
set "VENV_DIR=%REPO_ROOT%\.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "PY_LAUNCHER="
set "USE_UV="

echo ==========================================================================
echo   Real-Time Multimodal Voice Agent - one-time setup
echo   Repo: %REPO_ROOT%
echo ==========================================================================
echo.

echo [1/4] Locating a Python 3.11+ interpreter...
where uv >nul 2>&1
if errorlevel 1 goto :try_py_launcher

echo       uv found: .venv will use Python 3.11
set "USE_UV=1"
goto :have_python

:try_py_launcher
py -3.11 -c "import sys" >nul 2>&1
if errorlevel 1 goto :try_python
set "PY_LAUNCHER=py -3.11"
echo       Using py -3.11
goto :have_python

:try_python
python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1
if errorlevel 1 goto :no_python
set "PY_LAUNCHER=python"
echo       Using python from PATH
goto :have_python

:no_python
echo [ERROR] Python 3.11+ was not found.
echo         Install Python 3.11 from https://www.python.org/downloads/ or install uv,
echo         then run setup.bat again.
goto :fail

:have_python
echo.
echo [2/4] Creating .venv and installing requirements.txt...
if defined USE_UV goto :install_uv

%PY_LAUNCHER% -m venv "%VENV_DIR%"
if errorlevel 1 (
    echo [ERROR] Could not create the virtual environment at %VENV_DIR%.
    goto :fail
)
"%VENV_PY%" -m pip install --upgrade pip
if errorlevel 1 (
    echo [ERROR] Could not upgrade pip inside .venv.
    goto :fail
)
"%VENV_PY%" -m pip install -r "%REPO_ROOT%\requirements.txt"
if errorlevel 1 (
    echo [ERROR] Dependency installation failed. Check the output above.
    goto :fail
)
goto :check_venv

:install_uv
uv venv --python 3.11 --clear "%VENV_DIR%"
if errorlevel 1 (
    echo [ERROR] uv could not provision Python 3.11. Install it with: uv python install 3.11
    goto :fail
)
uv pip install --python "%VENV_PY%" -r "%REPO_ROOT%\requirements.txt"
if errorlevel 1 (
    echo [ERROR] Dependency installation failed. Check the output above.
    goto :fail
)

:check_venv
"%VENV_PY%" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)"
if errorlevel 1 (
    echo [ERROR] The .venv interpreter is older than Python 3.11. Delete .venv and retry.
    goto :fail
)

echo.
echo [3/4] Downloading models into models\ ...
echo       VAD, Smart Turn, Parakeet ASR, speaker ID, MobileCLIP2, face landmarks,
echo       Kokoro TTS, LFM3-VL GGUF weights and the llama.cpp CUDA llama-server.
echo       This is a multi-GB one-time download; already-verified files are skipped.
"%VENV_PY%" "%REPO_ROOT%\scripts\download_models.py"
if errorlevel 1 (
    echo [ERROR] Model provisioning failed. Re-run setup.bat to resume; verified files are kept.
    goto :fail
)

echo.
echo [4/4] Checking the GPU, ONNX Runtime providers, and provisioned models...
"%VENV_PY%" "%REPO_ROOT%\scripts\check_gpu.py"
if errorlevel 1 (
    echo [ERROR] This machine cannot run the voice agent yet: each [PROBLEM] above says what
    echo         failed, why, and how to fix it. Fix them and run setup.bat again.
    goto :fail
)

echo.
echo ==========================================================================
echo   Setup complete. Start the voice agent with: startup.bat
echo ==========================================================================
pause
exit /b 0

:fail
echo.
echo ==========================================================================
echo   Setup failed. Fix the error above and run setup.bat again.
echo ==========================================================================
pause
exit /b 1
