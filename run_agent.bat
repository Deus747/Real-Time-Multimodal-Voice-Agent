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
set "PATH=%MODELS_DIR%\bin_vulkan;%PATH%"
set "PYTHON_EXE=%REPO_ROOT%\.venv\Scripts\python.exe"

echo ========================================================================
echo   Real-Time Multimodal Voice Agent (Sub-500ms Video-to-Speech)
echo   Self-Contained Directory: %REPO_ROOT%
echo ========================================================================
echo.

if not exist "%PYTHON_EXE%" (
    echo [ERROR] Virtual environment not found at: %PYTHON_EXE%
    echo Run setup first: python -m venv .venv ^&^& .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

set "LFM3_READY=0"
set "STARTED_LLAMA=0"

if exist "%MODELS_DIR%\lfm3\LFM3-Omni-2B-Q8_0.gguf" (
    if exist "%MODELS_DIR%\bin_vulkan\llama-server.exe" (
        echo [1/3] Checking LFM3-Omni-2B server on http://127.0.0.1:8081 ...
        curl.exe -sf http://127.0.0.1:8081/health >nul 2>&1
        if !ERRORLEVEL! EQU 0 (
            echo [OK]  LFM3-Omni-2B llama-server is already running on port 8081.
            set "LFM3_READY=1"
        ) else (
            echo [1/3] Launching LFM3-Omni-2B Vulkan server ^(RTX 5060 Ti 16GB^)...
            start "LFM3-Omni-2B Server (Port 8081)" /min powershell -NoProfile -ExecutionPolicy Bypass -File "%REPO_ROOT%\scripts\start_lfm3_server.ps1"
            set "STARTED_LLAMA=1"
            echo       Waiting for LFM3-Omni-2B to load into VRAM ^(up to 40s^)...
            for /L %%i in (1,1,40) do (
                curl.exe -sf http://127.0.0.1:8081/health >nul 2>&1
                if !ERRORLEVEL! EQU 0 (
                    set "LFM3_READY=1"
                    goto :lfm3_check_done
                )
                timeout /t 1 /nobreak >nul
            )
        )
    )
)

:lfm3_check_done
if "%LFM3_READY%"=="1" (
    echo [OK]  LFM3-Omni-2B is LIVE on http://127.0.0.1:8081
) else (
    echo [WARN] LFM3-Omni-2B server did not become ready ^(eGPU disconnected or Vulkan unavailable^).
    echo        Continuing with local Simulation / CPU perception + 2D Avatar mode.
)

echo.
echo [2/3] Scheduling browser auto-open at http://127.0.0.1:8000 ...
if "%LFM3_READY%"=="1" (
    start "" /b powershell -NoProfile -ExecutionPolicy Bypass -Command "for ($i=0; $i -lt 30; $i++) { try { $r = Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/api/health -TimeoutSec 1; if ($r.StatusCode -eq 200) { try { Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/config/engine -ContentType 'application/json' -Body (@{profile='lfm3_omni'} | ConvertTo-Json -Compress) | Out-Null } catch {}; Start-Process 'http://127.0.0.1:8000'; break } } catch {}; Start-Sleep -Milliseconds 500 }"
) else (
    start "" /b powershell -NoProfile -ExecutionPolicy Bypass -Command "for ($i=0; $i -lt 30; $i++) { try { $r = Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/api/health -TimeoutSec 1; if ($r.StatusCode -eq 200) { Start-Process 'http://127.0.0.1:8000'; break } } catch {}; Start-Sleep -Milliseconds 500 }"
)

echo [3/3] Starting Multimodal Voice Agent server on http://127.0.0.1:8000 ...
echo       Press Ctrl+C in this window to stop both servers cleanly.
echo.

curl.exe -sf http://127.0.0.1:8000/api/health >nul 2>&1
if !ERRORLEVEL! EQU 0 (
    echo [WARN] Port 8000 is already serving /api/health. Stop the existing instance first or use the open browser tab.
    goto :cleanup_exit
)

"%PYTHON_EXE%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

:cleanup_exit
echo.
if "%STARTED_LLAMA%"=="1" (
    echo [CLEANUP] Stopping LFM3-Omni-2B llama-server.exe...
    taskkill /IM llama-server.exe /F >nul 2>&1
)
echo Done.
pause
endlocal
