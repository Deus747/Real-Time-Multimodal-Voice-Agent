@echo off
setlocal EnableExtensions EnableDelayedExpansion

cd /d "%~dp0"
set "REPO_ROOT=%CD%"
set "MODELS_DIR=%REPO_ROOT%\models"
set "HF_HOME=%MODELS_DIR%\hf_cache"
set "HUGGINGFACE_HUB_CACHE=%HF_HOME%\hub"
set "TRANSFORMERS_CACHE=%HF_HOME%\transformers"
set "TORCH_HOME=%MODELS_DIR%\torch_cache"
set "XDG_CACHE_HOME=%MODELS_DIR%\cache"
set "PYTHONUTF8=1"
set "PYTHON_EXE=%REPO_ROOT%\.venv\Scripts\python.exe"

echo ========================================================================
echo   Real-Time Multimodal Voice Agent (DeepSeek V4.1 + Parakeet + Kokoro)
echo   Self-Contained Directory: %REPO_ROOT%
echo ========================================================================
echo.

if not exist "%PYTHON_EXE%" (
    echo [ERROR] Virtual environment not found at: %PYTHON_EXE%
    echo Run setup first: python -m venv .venv ^&^& .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

curl.exe -sf http://127.0.0.1:8000/api/health >nul 2>&1
if !ERRORLEVEL! EQU 0 (
    echo [INFO] Voice Agent server is already running at http://127.0.0.1:8000
    start "" "http://127.0.0.1:8000"
    goto :done_exit
)

echo [1/2] Scheduling browser auto-open at http://127.0.0.1:8000 ...
start "" /b powershell -NoProfile -ExecutionPolicy Bypass -Command "for ($i=0; $i -lt 30; $i++) { try { $r = Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/api/health -TimeoutSec 1; if ($r.StatusCode -eq 200) { Start-Process 'http://127.0.0.1:8000'; break } } catch {}; Start-Sleep -Milliseconds 300 }"

echo [2/2] Starting Multimodal Voice Agent server on http://127.0.0.1:8000 ...
echo       Press Ctrl+C in this window to stop cleanly.
echo.

"%PYTHON_EXE%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

:done_exit
echo.
echo Done.
pause
endlocal
