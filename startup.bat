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

echo ==========================================================================
echo   Real-Time Multimodal Voice Agent (LFM3-VL-2B + Parakeet + Kokoro, GPU)
echo   http://127.0.0.1:8000
echo ==========================================================================
echo.

if not exist "%PYTHON_EXE%" (
    echo [ERROR] Virtual environment not found at: %PYTHON_EXE%
    echo         Run setup.bat first.
    pause
    exit /b 1
)

curl.exe -sf http://127.0.0.1:8000/api/health >nul 2>&1
if not errorlevel 1 (
    echo [INFO] Voice Agent is already running at http://127.0.0.1:8000
    start "" "http://127.0.0.1:8000"
    echo Done.
    pause
    exit /b 0
)

echo [1/2] Scheduling browser auto-open once /api/health answers...
start "" /b powershell -NoProfile -ExecutionPolicy Bypass -Command "for ($i=0; $i -lt 180; $i++) { try { $r = Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/api/health -TimeoutSec 1; if ($r.StatusCode -eq 200) { Start-Process 'http://127.0.0.1:8000'; break } } catch {}; Start-Sleep -Milliseconds 500 }"

echo [2/2] Starting the server on http://127.0.0.1:8000 ...
echo       The first start warms the GPU models (VAD, Smart Turn, Parakeet ASR,
echo       Kokoro TTS and LFM3-VL) and takes roughly 30-60 s; the page stays on
echo       "Connect" until warmup finishes. Press Ctrl+C here to stop cleanly.
echo.
echo       llama-server (models\bin) is started automatically. Set LLAMA_SERVER_BIN
echo       in the environment to use a different llama-server executable.
echo.

"%PYTHON_EXE%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

echo.
echo Done.
pause
endlocal
